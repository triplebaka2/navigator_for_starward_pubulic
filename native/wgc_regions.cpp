#define NOMINMAX
#include <windows.h>
#include <roapi.h>
#include <d3d11.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <memory>

namespace cap = winrt::Windows::Graphics::Capture;
namespace dx = winrt::Windows::Graphics::DirectX;
using access_t = ::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess;
using winrt::check_hresult;

// All D3D operations run on the caller's thread. Only a wake event is shared
// with the frame-pool callback, which can outlive the session during teardown.
struct Reader {
    winrt::com_ptr<ID3D11Device> device;
    winrt::com_ptr<ID3D11DeviceContext> context;
    winrt::com_ptr<ID3D11Texture2D> staging;
    cap::GraphicsCaptureItem item{nullptr};
    cap::Direct3D11CaptureFramePool pool{nullptr};
    cap::GraphicsCaptureSession session{nullptr};
    cap::Direct3D11CaptureFrame frame{nullptr};
    std::shared_ptr<winrt::handle> wake = std::make_shared<winrt::handle>(CreateEventW(nullptr, FALSE, FALSE, nullptr));
    int width{}, height{};
    ~Reader() {
        try { if (frame) frame.Close(); } catch (...) {}
        try { if (session) session.Close(); } catch (...) {}
        try { if (pool) pool.Close(); } catch (...) {}
    }
};

#define API extern "C" __declspec(dllexport) HRESULT __stdcall
API OpenRegions(HWND window, int interval, Reader** out) noexcept {
    HRESULT init = RoInitialize(RO_INIT_MULTITHREADED);
    if (FAILED(init) && init != RPC_E_CHANGED_MODE) return init;
    try {
        auto r = std::make_unique<Reader>();
        if (!*r->wake) winrt::throw_last_error();
        check_hresult(D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT, nullptr, 0, D3D11_SDK_VERSION,
            r->device.put(), nullptr, r->context.put()));
        winrt::com_ptr<IInspectable> inspectable;
        check_hresult(CreateDirect3D11DeviceFromDXGIDevice(r->device.as<IDXGIDevice>().get(), inspectable.put()));
        auto device = inspectable.as<dx::Direct3D11::IDirect3DDevice>();
        auto factory = winrt::get_activation_factory<cap::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
        check_hresult(factory->CreateForWindow(window, winrt::guid_of<cap::IGraphicsCaptureItem>(), winrt::put_abi(r->item)));
        auto size = r->item.Size();
        r->width = size.Width;
        r->height = size.Height;
        r->pool = cap::Direct3D11CaptureFramePool::CreateFreeThreaded(device,
            dx::DirectXPixelFormat::B8G8R8A8UIntNormalized, 2, size);
        r->session = r->pool.CreateCaptureSession(r->item);
        try { r->session.IsCursorCaptureEnabled(false); } catch (...) {}
        try { r->session.IsBorderRequired(false); } catch (...) {}
        try { r->session.MinUpdateInterval(std::chrono::milliseconds(interval)); } catch (...) {}
        r->pool.FrameArrived([wake = r->wake](auto const&, auto const&) { SetEvent(wake->get()); });
        r->session.StartCapture();
        *out = r.release();
        return init == RPC_E_CHANGED_MODE ? S_FALSE : S_OK;
    } catch (...) {
        auto hr = winrt::to_hresult();
        if (SUCCEEDED(init)) RoUninitialize();
        return hr;
    }
}

API CloseRegions(Reader* r, BOOL uninit) noexcept {
    delete r;
    if (uninit) RoUninitialize();
    return S_OK;
}

API NextRegions(Reader* r, int* width, int* height) noexcept {
    try {
        r->frame = nullptr;
        auto end = GetTickCount64() + 500;
        while (!r->frame) {
            r->frame = r->pool.TryGetNextFrame();
            if (r->frame) break;
            auto now = GetTickCount64();
            if (now >= end || WaitForSingleObject(r->wake->get(), DWORD(end - now)) != WAIT_OBJECT_0) return S_FALSE;
        }
        if (auto newer = r->pool.TryGetNextFrame()) r->frame = newer;
        auto size = r->frame.ContentSize();
        if (size.Width != r->width || size.Height != r->height) return HRESULT_FROM_WIN32(ERROR_RETRY);
        *width = size.Width;
        *height = size.Height;
        return S_OK;
    } catch (...) { return winrt::to_hresult(); }
}

// Rectangles are disjoint client-local x,y,w,h. Staging retains the source
// layout, but only initialized subrectangles are copied to the caller.
API ReadRegions(Reader* r, int left, int top, int w, int h, const int* boxes,
                int count, unsigned char* dst, size_t capacity) noexcept {
    try {
        auto frame = std::exchange(r->frame, nullptr);
        if (!frame || !dst || w <= 0 || h <= 0 || left < 0 || top < 0 ||
            w > r->width - left || h > r->height - top || capacity < size_t(w)*h*4 ||
            count < 0 || (count && !boxes)) return E_INVALIDARG;
        if (!count) return S_OK;
        winrt::com_ptr<ID3D11Texture2D> src;
        check_hresult(frame.Surface().as<access_t>()->GetInterface(IID_PPV_ARGS(src.put())));
        if (!r->staging) {
            D3D11_TEXTURE2D_DESC desc{};
            src->GetDesc(&desc);
            if (desc.Width < UINT(r->width) || desc.Height < UINT(r->height)) return E_INVALIDARG;
            desc.BindFlags = desc.MiscFlags = 0;
            desc.Usage = D3D11_USAGE_STAGING;
            desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
            check_hresult(r->device->CreateTexture2D(&desc, nullptr, r->staging.put()));
        }
        for (int i = 0; i < count; ++i) {
            auto b = boxes + 4*i;
            if (b[0] < 0 || b[1] < 0 || b[2] <= 0 || b[3] <= 0 ||
                b[2] > w-b[0] || b[3] > h-b[1]) return E_INVALIDARG;
            UINT x = left+b[0], y = top+b[1];
            D3D11_BOX box{x,y,0,x+b[2],y+b[3],1};
            r->context->CopySubresourceRegion(r->staging.get(),0,b[0],b[1],0,src.get(),0,&box);
        }
        D3D11_MAPPED_SUBRESOURCE map{};
        check_hresult(r->context->Map(r->staging.get(),0,D3D11_MAP_READ,0,&map));
        for (int i = 0; i < count; ++i) {
            auto b = boxes + 4*i;
            for (int y = b[1]; y < b[1]+b[3]; ++y)
                memcpy(dst + (size_t(y)*w+b[0])*4,
                       static_cast<unsigned char*>(map.pData)+size_t(y)*map.RowPitch+b[0]*4, b[2]*4);
        }
        r->context->Unmap(r->staging.get(),0);
        return S_OK;
    } catch (...) { return winrt::to_hresult(); }
}
