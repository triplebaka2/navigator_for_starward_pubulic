#include <windows.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <windows.graphics.capture.interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <atomic>
#include <mutex>
#include <new>
#include <wrl/client.h>

using Microsoft::WRL::ComPtr;
using namespace winrt;
namespace WGC = winrt::Windows::Graphics::Capture;
namespace WDX = winrt::Windows::Graphics::DirectX;
namespace WDXD3D = winrt::Windows::Graphics::DirectX::Direct3D11;
using DxgiAccess = ::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess;

using cl_int = int;
using cl_uint = unsigned int;
using cl_ulong = unsigned long long;
using cl_mem_flags = cl_ulong;
using cl_context_properties = intptr_t;
using cl_platform_id = void*;
using cl_device_id = void*;
using cl_context = void*;
using cl_command_queue = void*;
using cl_mem = void*;
using ClGetPlatformIDs = cl_int(WINAPI*)(cl_uint, cl_platform_id*, cl_uint*);
using ClGetPlatformInfo = cl_int(WINAPI*)(cl_platform_id, cl_uint, size_t, void*, size_t*);
using ClGetDeviceIDsFromD3D11NV = cl_int(WINAPI*)(cl_platform_id, cl_uint, void*, cl_uint,
                                                  cl_uint, cl_device_id*, cl_uint*);
using ClCreateContext = cl_context(WINAPI*)(const cl_context_properties*, cl_uint,
                                             const cl_device_id*, void*, void*, cl_int*);
using ClCreateCommandQueue = cl_command_queue(WINAPI*)(cl_context, cl_device_id,
                                                        cl_ulong, cl_int*);
using ClCreateFromD3D11Texture2DNV = cl_mem(WINAPI*)(cl_context, cl_mem_flags,
                                                      ID3D11Texture2D*, UINT, cl_int*);
using ClQueueInteropObjects = cl_int(WINAPI*)(cl_command_queue, cl_uint, const cl_mem*,
                                               cl_uint, const void*, void*);
using ClRelease = cl_int(WINAPI*)(void*);

struct OpenClInterop {
    HMODULE module{};
    cl_context context{};
    cl_command_queue queue{};
    ClGetDeviceIDsFromD3D11NV get_devices{};
    ClCreateFromD3D11Texture2DNV create_image{};
    ClQueueInteropObjects acquire{};
    ClQueueInteropObjects release{};
    ClRelease release_mem{};
    ClRelease release_queue{};
    ClRelease release_context{};
    std::mutex mutex;
};

namespace {

struct Capture {
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11DeviceContext> context;
    WDXD3D::IDirect3DDevice winrt_device{nullptr};
    WGC::GraphicsCaptureItem item{nullptr};
    WGC::Direct3D11CaptureFramePool pool{nullptr};
    WGC::GraphicsCaptureSession session{nullptr};
    event_token frame_token{};
    std::mutex mutex;
    ComPtr<ID3D11Texture2D> latest;
    UINT width{};
    UINT height{};
    std::atomic<unsigned long long> sequence{0};
    OpenClInterop opencl;
    bool closed{};
};

HRESULT MakeCaptureItem(HWND hwnd, WGC::GraphicsCaptureItem* item) {
    auto factory = get_activation_factory<WGC::GraphicsCaptureItem>();
    auto interop = factory.as<IGraphicsCaptureItemInterop>();
    return interop->CreateForWindow(hwnd, guid_of<WGC::IGraphicsCaptureItem>(),
                                    reinterpret_cast<void**>(winrt::put_abi(*item)));
}

void OnFrame(Capture* capture, WGC::Direct3D11CaptureFramePool const& sender,
             winrt::Windows::Foundation::IInspectable const&) noexcept {
    try {
        auto frame = sender.TryGetNextFrame();
        if (!frame) return;
        auto surface = frame.Surface();
        auto access = surface.as<DxgiAccess>();

        ComPtr<ID3D11Texture2D> source;
        HRESULT hr = access->GetInterface(IID_PPV_ARGS(&source));
        if (FAILED(hr)) return;

        D3D11_TEXTURE2D_DESC desc{};
        source->GetDesc(&desc);
        desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
        // NVIDIA's cl_nv_d3d11_sharing rejects NTHANDLE resources here;
        // legacy shared keyed-mutex resources import successfully.
        desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX;
        desc.CPUAccessFlags = 0;
        desc.Usage = D3D11_USAGE_DEFAULT;

        ComPtr<ID3D11Texture2D> shared;
        hr = capture->device->CreateTexture2D(&desc, nullptr, &shared);
        if (FAILED(hr)) return;
        ComPtr<IDXGIKeyedMutex> shared_mutex;
        hr = shared.As(&shared_mutex);
        if (FAILED(hr) || FAILED(shared_mutex->AcquireSync(0, 1000))) return;
        capture->context->CopyResource(shared.Get(), source.Get());
        hr = shared_mutex->ReleaseSync(1);
        if (FAILED(hr)) return;

        {
            std::lock_guard<std::mutex> lock(capture->mutex);
            capture->latest = std::move(shared);
            capture->width = desc.Width;
            capture->height = desc.Height;
            capture->sequence.fetch_add(1, std::memory_order_release);
        }
    } catch (...) {
    }
}

}  // namespace

namespace {

bool InitOpenClInterop(Capture* capture) {
    auto& cl = capture->opencl;
    std::lock_guard<std::mutex> lock(cl.mutex);
    if (cl.context) return true;
    cl.module = LoadLibraryW(L"OpenCL.dll");
    if (!cl.module) return false;
    auto get_platforms = reinterpret_cast<ClGetPlatformIDs>(
        GetProcAddress(cl.module, "clGetPlatformIDs"));
    auto get_platform_info = reinterpret_cast<ClGetPlatformInfo>(
        GetProcAddress(cl.module, "clGetPlatformInfo"));
    auto get_extension = reinterpret_cast<void* (WINAPI*)(cl_platform_id, const char*)>(
        GetProcAddress(cl.module, "clGetExtensionFunctionAddressForPlatform"));
    auto create_context = reinterpret_cast<ClCreateContext>(
        GetProcAddress(cl.module, "clCreateContext"));
    auto create_queue = reinterpret_cast<ClCreateCommandQueue>(
        GetProcAddress(cl.module, "clCreateCommandQueue"));
    if (!get_platforms || !get_platform_info || !get_extension ||
        !create_context || !create_queue) return false;
    cl_uint count{};
    if (get_platforms(0, nullptr, &count) != 0 || count == 0) return false;
    std::vector<cl_platform_id> platforms(count);
    if (get_platforms(count, platforms.data(), nullptr) != 0) return false;

    for (auto platform : platforms) {
        size_t bytes{};
        if (get_platform_info(platform, 0x0904, 0, nullptr, &bytes) != 0 || !bytes) continue;
        std::string extensions(bytes, '\0');
        if (get_platform_info(platform, 0x0904, bytes, extensions.data(), nullptr) != 0 ||
            extensions.find("cl_nv_d3d11_sharing") == std::string::npos) continue;
        cl.get_devices = reinterpret_cast<ClGetDeviceIDsFromD3D11NV>(
            get_extension(platform, "clGetDeviceIDsFromD3D11NV"));
        cl.create_image = reinterpret_cast<ClCreateFromD3D11Texture2DNV>(
            get_extension(platform, "clCreateFromD3D11Texture2DNV"));
        cl.acquire = reinterpret_cast<ClQueueInteropObjects>(
            get_extension(platform, "clEnqueueAcquireD3D11ObjectsNV"));
        cl.release = reinterpret_cast<ClQueueInteropObjects>(
            get_extension(platform, "clEnqueueReleaseD3D11ObjectsNV"));
        if (!cl.get_devices || !cl.create_image || !cl.acquire || !cl.release) continue;
        cl_uint device_count{};
        if (cl.get_devices(platform, 0x4019, capture->device.Get(), 0x401B,
                           0, nullptr, &device_count) != 0 || !device_count) continue;
        std::vector<cl_device_id> devices(device_count);
        if (cl.get_devices(platform, 0x4019, capture->device.Get(), 0x401B,
                           device_count, devices.data(), nullptr) != 0) continue;
        const cl_context_properties properties[] = {
            0x1084, reinterpret_cast<cl_context_properties>(platform),
            0x401D, reinterpret_cast<cl_context_properties>(capture->device.Get()), 0};
        cl_int error{};
        cl.context = create_context(properties, 1, devices.data(), nullptr, nullptr, &error);
        if (!cl.context || error) { cl.context = nullptr; continue; }
        cl.queue = create_queue(cl.context, devices[0], 0, &error);
        if (!cl.queue || error) {
            cl.release_context = reinterpret_cast<ClRelease>(GetProcAddress(cl.module, "clReleaseContext"));
            if (cl.release_context) cl.release_context(cl.context);
            cl.context = nullptr;
            continue;
        }
        cl.release_mem = reinterpret_cast<ClRelease>(GetProcAddress(cl.module, "clReleaseMemObject"));
        cl.release_queue = reinterpret_cast<ClRelease>(GetProcAddress(cl.module, "clReleaseCommandQueue"));
        cl.release_context = reinterpret_cast<ClRelease>(GetProcAddress(cl.module, "clReleaseContext"));
        return true;
    }
    return false;
}

}  // namespace

extern "C" __declspec(dllexport) Capture* __stdcall WgcGpuCreate(HWND hwnd) noexcept {
    if (!hwnd || !IsWindow(hwnd)) return nullptr;
    try {
        init_apartment(apartment_type::multi_threaded);
        auto capture = std::make_unique<Capture>();

        D3D_FEATURE_LEVEL level{};
        const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
        HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr,
            D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels, ARRAYSIZE(levels), D3D11_SDK_VERSION,
            &capture->device, &level, &capture->context);
        if (FAILED(hr)) return nullptr;

        ComPtr<IDXGIDevice> dxgi_device;
        hr = capture->device.As(&dxgi_device);
        if (FAILED(hr)) return nullptr;
        ComPtr<IInspectable> inspectable_device;
        hr = CreateDirect3D11DeviceFromDXGIDevice(dxgi_device.Get(), &inspectable_device);
        if (FAILED(hr)) return nullptr;
        copy_from_abi(capture->winrt_device, inspectable_device.Get());

        hr = MakeCaptureItem(hwnd, &capture->item);
        if (FAILED(hr)) return nullptr;
        auto size = capture->item.Size();
        if (size.Width <= 0 || size.Height <= 0) return nullptr;

        capture->pool = WGC::Direct3D11CaptureFramePool::CreateFreeThreaded(
            capture->winrt_device, WDX::DirectXPixelFormat::B8G8R8A8UIntNormalized, 2, size);
        capture->session = capture->pool.CreateCaptureSession(capture->item);
        capture->frame_token = capture->pool.FrameArrived(
            [raw = capture.get()](auto const& sender, auto const& args) {
                OnFrame(raw, sender, args);
            });
        capture->session.StartCapture();
        return capture.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" __declspec(dllexport) HRESULT __stdcall WgcGpuGetLatest(
    Capture* capture, ID3D11Texture2D** texture, UINT* width, UINT* height,
    unsigned long long* sequence) noexcept {
    if (!capture || !texture || !width || !height || !sequence) return E_INVALIDARG;
    std::lock_guard<std::mutex> lock(capture->mutex);
    if (!capture->latest) return S_FALSE;
    *texture = capture->latest.Get();
    (*texture)->AddRef();
    *width = capture->width;
    *height = capture->height;
    *sequence = capture->sequence.load(std::memory_order_acquire);
    return S_OK;
}

extern "C" __declspec(dllexport) ID3D11Device* __stdcall WgcGpuGetDevice(
    Capture* capture) noexcept {
    if (!capture) return nullptr;
    capture->device->AddRef();
    return capture->device.Get();
}

extern "C" __declspec(dllexport) void __stdcall WgcGpuReleaseTexture(
    ID3D11Texture2D* texture) noexcept {
    if (texture) texture->Release();
}

extern "C" __declspec(dllexport) HRESULT __stdcall WgcGpuAcquireTexture(
    ID3D11Texture2D* texture, unsigned long long key, DWORD timeout_ms) noexcept {
    if (!texture) return E_INVALIDARG;
    ComPtr<IDXGIKeyedMutex> mutex;
    HRESULT hr = texture->QueryInterface(IID_PPV_ARGS(&mutex));
    if (FAILED(hr)) return hr;
    return mutex->AcquireSync(key, timeout_ms);
}

extern "C" __declspec(dllexport) HRESULT __stdcall WgcGpuReleaseTextureKey(
    ID3D11Texture2D* texture, unsigned long long key) noexcept {
    if (!texture) return E_INVALIDARG;
    ComPtr<IDXGIKeyedMutex> mutex;
    HRESULT hr = texture->QueryInterface(IID_PPV_ARGS(&mutex));
    if (FAILED(hr)) return hr;
    return mutex->ReleaseSync(key);
}

extern "C" __declspec(dllexport) HRESULT __stdcall WgcGpuOpenClGetHandles(
    Capture* capture, void** context, void** queue) noexcept {
    if (!capture || !context || !queue) return E_INVALIDARG;
    if (!InitOpenClInterop(capture)) return E_NOTIMPL;
    *context = capture->opencl.context;
    *queue = capture->opencl.queue;
    return S_OK;
}

extern "C" __declspec(dllexport) HRESULT __stdcall WgcGpuOpenClImportTexture(
    Capture* capture, ID3D11Texture2D* texture, void** image) noexcept {
    if (!capture || !texture || !image) return E_INVALIDARG;
    if (!InitOpenClInterop(capture)) return E_NOTIMPL;
    cl_int error{};
    auto resource = capture->opencl.create_image(capture->opencl.context, 1, texture, 0, &error);
    if (!resource || error) return HRESULT_FROM_WIN32(ERROR_NOT_SUPPORTED);
    *image = resource;
    return S_OK;
}

extern "C" __declspec(dllexport) HRESULT __stdcall WgcGpuOpenClAcquire(
    Capture* capture, void* image) noexcept {
    if (!capture || !image || !InitOpenClInterop(capture)) return E_INVALIDARG;
    auto resource = static_cast<cl_mem>(image);
    return capture->opencl.acquire(capture->opencl.queue, 1, &resource, 0, nullptr, nullptr) == 0
        ? S_OK : E_FAIL;
}

extern "C" __declspec(dllexport) HRESULT __stdcall WgcGpuOpenClRelease(
    Capture* capture, void* image) noexcept {
    if (!capture || !image || !InitOpenClInterop(capture)) return E_INVALIDARG;
    auto resource = static_cast<cl_mem>(image);
    return capture->opencl.release(capture->opencl.queue, 1, &resource, 0, nullptr, nullptr) == 0
        ? S_OK : E_FAIL;
}

extern "C" __declspec(dllexport) void __stdcall WgcGpuOpenClReleaseImage(
    Capture* capture, void* image) noexcept {
    if (capture && image && capture->opencl.release_mem)
        capture->opencl.release_mem(image);
}

extern "C" __declspec(dllexport) void __stdcall WgcGpuDestroy(Capture* capture) noexcept {
    if (!capture) return;
    try {
        capture->session.Close();
        capture->pool.FrameArrived(capture->frame_token);
        capture->pool.Close();
        capture->session = nullptr;
        capture->pool = nullptr;
        capture->item = nullptr;
        capture->winrt_device = nullptr;
    } catch (...) {
    }
    if (capture->opencl.release_queue && capture->opencl.queue)
        capture->opencl.release_queue(capture->opencl.queue);
    if (capture->opencl.release_context && capture->opencl.context)
        capture->opencl.release_context(capture->opencl.context);
    if (capture->opencl.module) FreeLibrary(capture->opencl.module);
    delete capture;
}
