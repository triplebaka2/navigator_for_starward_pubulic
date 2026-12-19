"""Offline analysis of local diagnostics, PresentMon CSVs and replay marks."""
from collections import Counter, defaultdict
import csv
import json
import math
from statistics import fmean


GROUPS = {
    '自己被击落': ('self_down', 'self_awaken_down'),
    '队友被击落': ('mate_down', 'mate_awaken_down'),
    '觉醒': ('mate_awaken', 'self_awaken', 'enemy_awaken'),
    '大招就绪': ('ult_ready',),
    '低血量提醒': ('hp_low_self', 'hp_low_mate', 'hp_low_enemy'),
    '队友被集火': ('mate_focus',),
    '胜利/失败结算': ('match_win', 'match_lose'),
}


def lines(path):
    with path.open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f'{path} 第 {number} 行 JSON 无效') from exc
            if not isinstance(row, dict):
                raise ValueError(f'{path} 第 {number} 行需要 JSON 对象')
            yield row


def stats(samples):
    values = sorted(v for v in samples if type(v) in (int, float) and math.isfinite(v))
    if not values:
        return {}
    return dict(n=len(values), mean=round(fmean(values), 3), peak=round(values[-1], 3),
                **{f'p{p}': round(values[math.ceil(len(values)*p/100)-1], 3) for p in (50, 95, 99)})


def presentmon(path):
    chains = defaultdict(list)
    invalid = 0
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        key = next((k for k in ('FrameTime', 'MsBetweenPresents', 'CPUFrameTime')
                    if k in (reader.fieldnames or [])), None)
        if not key:
            raise ValueError(f'{path} 缺少帧时间列')
        for row in reader:
            try:
                ms = float(row[key])
            except (TypeError, ValueError):
                ms = 0
            if not math.isfinite(ms) or ms <= 0:
                invalid += 1
                continue
            chains[row.get('ProcessID'), row.get('SwapChainAddress')].append(ms)
    if not chains:
        raise ValueError(f'{path} 没有有效帧')
    chain = max(chains, key=lambda k: len(chains[k]))
    values = chains[chain]
    return dict(file=str(path), column=key, pid=chain[0], swap_chain=chain[1], invalid=invalid,
                excluded_chains=len(chains)-1, frame_ms=stats(values), fps=round(1000/fmean(values), 2),
                over_33ms_percent=round(100*sum(v > 1000/30 for v in values)/len(values), 2))


def evaluate(records, marks, source, window=2.5, complete=False):
    """One trigger per positive mark. Generic review notes carry no event class."""
    truth, notes = [], []
    for row in marks:
        if row.get('video', source) != source:
            raise ValueError(f'标注录像与会话不一致，期望 {source}')
        label = row.get('event') or row.get('label')
        if label in ('误报', '漏报'):
            notes.append(row)
            continue
        if not label or (not row.get('event') and label not in GROUPS):
            raise ValueError(f'未知标注 {label}，精确事件请使用 event 字段')
        stamp = row.get('video_seconds')
        if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < 0:
            raise ValueError('标注时间无效')
        truth.append((stamp, label, GROUPS.get(label, (label,))))
    covered = {event for _, _, events in truth for event in events}
    alerts = sorted((r['video_seconds'], r['event']) for r in records
                    if r.get('kind') in ('alert', 'event') and r.get('event') in covered
                    and isinstance(r.get('video_seconds'), (float, int)))
    hits, missed = [], []
    for stamp, label, events in sorted(truth, key=lambda t: (t[0], len(t[2]))):
        found = False
        for i, (at, event) in enumerate(alerts):
            if at > stamp + window:
                break
            if event in events and at >= stamp:
                alerts.pop(i)
                hits.append(dict(label=label, event=event, at=stamp, delay_ms=round((at-stamp)*1000, 2)))
                found = True
                break
        if not found:
            missed.append(dict(label=label, at=stamp))
    return dict(matches=hits, misses=missed, unmatched=alerts, notes=notes,
                recall=round(len(hits)/len(truth), 4) if truth else None,
                false_positives=len(alerts) if complete and truth else None,
                latency_ms=stats(hit['delay_ms'] for hit in hits))


def summarize(rows):
    end = next((r for r in reversed(rows) if r['kind'] == 'performance_summary'), None)
    if not end or not end.get('frames'):
        raise ValueError('会话缺少完整性能汇总或有效画面')
    samples = [r for r in rows if r['kind'] == 'performance']
    resources = [r for r in rows if r['kind'] == 'resource']
    processes = [r.get('processes', {}).get('recognition', {}) for r in resources]
    gpu = []
    for row, proc in zip(resources, processes):
        adapters = row.get('gpu', {}).get('processes', {}).get(str(proc.get('pid')), [])
        gpu.append(max((a['busiest_engine_percent'] for a in adapters
                        if isinstance(a.get('busiest_engine_percent'), (int, float))), default=None))
    workers = defaultdict(Counter)
    for row in rows:
        for key, item in row.get('background_work', row.get('background_work_tail', {})).items():
            workers[key].update({name: item.get(name, 0) for name in ('calls', 'errors', 'wall_ms', 'thread_cpu_ms')})
    stages = defaultdict(float)
    for row in samples:
        for key, value in row.get('stage_ms_avg', {}).items():
            stages[key] += value * row['frames']
    n = sum(r['frames'] for r in samples)
    result = {k: end.get(k) for k in ('session_id', 'source', 'recognition_backend', 'frames',
                                     'processing_fps', 'elapsed_seconds', 'event_counts', 'stress_loop')}
    if not result['recognition_backend']:
        result['recognition_backend'] = next((r.get('configuration', {}).get('recognition_backend')
                                              for r in rows if r.get('kind') == 'resource_start'), None)
    result.update(cpu_percent=stats(p.get('cpu_percent_machine') for p in processes),
                  gpu_percent=stats(gpu), capture_interval_avg_ms=stats(r.get('capture_ms_avg') for r in samples),
                  trigger_call_ms=stats(r.get('trigger_latency_ms') for r in rows),
                  queue=stats(r.get('recognition_budget', {}).get('queue_depth') for r in samples),
                  stages_ms_per_frame={k: round(v/n, 3) for k, v in stages.items() if n},
                  workers={k: dict(v, mean_ms=round(v['wall_ms']/max(1, v['calls']), 3)) for k, v in workers.items()})
    for key, field, divisor in [('rss_mib', 'working_set_bytes', 1024**2), ('threads', 'threads', 1)]:
        data = [p[field]/divisor for p in processes if isinstance(p.get(field), (float, int))]
        result[key] = stats(data)
        if data:
            result[key].update(first=round(data[0], 2), last=round(data[-1], 2), delta=round(data[-1]-data[0], 2))
    return result
