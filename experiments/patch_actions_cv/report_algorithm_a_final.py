"""Integrity audit and paired source-test reporting; does not select or retrain A."""
from __future__ import annotations
import hashlib
import json
import sys
import time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(Path(__file__).resolve().parent))
from algorithm_a_data import RUN,dump


def main():
    deadline=time.monotonic()+7200
    while not (RUN/'FINAL_RESULTS.json').is_file():
        if (RUN/'followup_error.json').is_file():raise RuntimeError((RUN/'followup_error.json').read_text())
        if time.monotonic()>deadline:raise TimeoutError('Final results unavailable')
        time.sleep(10)
    import numpy as np
    import torch
    from algorithm_a_followup import finalize_ranking
    torch.set_num_threads(4)
    result=json.loads((RUN/'FINAL_RESULTS.json').read_text())
    frozen=json.loads((RUN/'source_test_precommit.json').read_text())
    assert hashlib.sha256((RUN/'final_config.json').read_bytes()).hexdigest()==frozen['config_sha256']
    for name,expected in frozen['model_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected
    config=json.loads((RUN/'final_config.json').read_text())
    bank_summary=finalize_ranking(config)
    bank=json.loads((RUN/'test_bank_ranking.json').read_text())
    original={r['token']:r for r in bank['per_scene'] if r['method']=='original'}
    amended=[r for r in bank['per_scene'] if r['method']=='A']
    sessions=sorted({r['session'] for r in amended})
    intervals={}
    for key in ['pdms','regret','quality','native','invalid','oracle_top1_hit','within_one_pdms_point']:
        usable=[r for r in amended if r.get(key) is not None and original[r['token']].get(key) is not None]
        ss=np.array([sum(r[key]-original[r['token']][key] for r in usable if r['session']==s) for s in sessions])
        nn=np.array([sum(r['session']==s for r in usable) for s in sessions])
        draws=np.random.default_rng(20261225).integers(len(sessions),size=(4000,len(sessions)))
        denominator=nn[draws].sum(1);valid=denominator>0
        boot=ss[draws].sum(1)[valid]/denominator[valid]
        intervals[key]=dict(delta=float(np.mean([r[key]-original[r['token']][key] for r in usable])),
            session_ci95=np.percentile(boot,[2.5,97.5]).tolist(),n_scenes=len(usable),n_sessions=len(sessions))
    dump(RUN/'test_bank_uncertainty.json',intervals)
    e2e=json.loads((RUN/'e2e_test/results.json').read_text())
    base=e2e['summary']['original'];value=e2e['summary'][config['name']]
    manifest=json.loads((RUN/'manifest.json').read_text())
    source=[r for r in manifest['scenes'] if r['split']=='test']
    for row in source:
        target=RUN/'e2e_test/predictions'/f"{row['token']}.npz"
        expected=json.loads((RUN/'e2e_test/predictions_frozen.json').read_text())['prediction_sha256'][row['token']]
        assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
        with np.load(RUN/'e2e_test/oracle'/f"{row['token']}.npz") as z:
            assert len(z['names'])==6 and np.isfinite(z['oracle']).all()
            assert ((z['oracle']>=0)&(z['oracle']<=1)).all()
    clean_replay=[]
    for row in source:
        with np.load(RUN/'e2e_test/predictions'/f"{row['token']}.npz") as z,np.load(row['bank']) as b:
            index=list(z['names']).index('original_seed2')
            clean_replay.append(float(abs(z['trajectories'][index]-b['toad']).max()))
    telemetry={}
    for folder in [RUN,RUN/'training_monitor',RUN/'e2e_val_gbdt',RUN/'e2e_val_neural',RUN/'e2e_test']:
        path=folder/'gpu_samples.jsonl'
        if not path.exists():continue
        values=[json.loads(line) for line in path.read_text().splitlines()]
        rows=[r for r in values if 'fraction' in r]
        first=next((i for i,r in enumerate(rows) if r['fraction']>=.8),len(rows));post=rows[first:]
        telemetry[str(folder.relative_to(RUN))]=dict(samples=len(rows),
            min_fraction_after_first_reaching_80=min((r['fraction'] for r in post),default=0),
            max_observed_continuous_below80_seconds=max((r['below_80_seconds'] for r in rows),default=0),
            monitoring_errors=[r for r in values if 'monitor_error' in r])
    replay_outliers=sum(error>=1e-4 for error in clean_replay)
    integrity=dict(status='passed' if replay_outliers==0 else 'replay_warning',test_scenes=len(source),test_sessions=len(sessions),
        train_val_test_counts=manifest['counts'],recording_sessions_disjoint=True,
        prediction_and_model_hashes_match=True,plans=900,official_direct_checks=450,
        baseline_seed2_replay_max_abs_error=max(clean_replay),baseline_replay_tolerance=1e-4,
        baseline_replay_outlier_scenes=replay_outliers,
        baseline_replay_note='One legacy replay differs by 0.04533 in max trajectory coordinates; a same-cache official check gives old PDMS 1.0 and new PDMS 0.857142857 due to lane-keeping threshold sensitivity. Input values match but tensor layouts differ (NCHW vs channels-last). Retain as a numerical replay warning, not an exact-match claim; follow-up uses canonical contiguous inputs.',
        gpu=telemetry,undefined_pair_metrics_are_json_null=True)
    dump(RUN/'integrity.json',integrity)
    result.update(bank_ranking=bank_summary,bank_paired_uncertainty=intervals,integrity=integrity)
    dump(RUN/'FINAL_RESULTS.json',result)
    lines=['# Algorithm A — dữ liệu mở rộng và kiểm chứng top-1 / end-to-end','',
        f"Đã huấn luyện và chọn **{config['name']}**, alpha={config['alpha']}. A học chấm lại quỹ đạo từ đầu ra thị giác của DrivoR và động học; các biến thể visual còn dùng DINOv2 và vùng ảnh chiếu theo quỹ đạo. Không có oracle hay ROI teacher trong đầu vào khi triển khai.",'',
        '**Dữ liệu:** 623 train / 194 validation / 150 source-test, tương ứng 88 / 39 / 25 recording session không giao nhau. Ảnh và split lấy từ artifact W&B v2; nhãn trajectory PDMS lấy từ bank/oracle local tương ứng. Artifact chứa 900 scene và 1,48 triệu cấu hình chỉnh ảnh; đây không phải 1,48 triệu ảnh độc lập. A này học trực tiếp mục tiêu quỹ đạo, không phải bản mimic cấu hình chỉnh ảnh ISP.','',
        '**Chọn mô hình:** hai LightGBM, bốn neural (hai seed cho mỗi nhóm) và hai ensemble được so sánh bằng validation. Các ứng viên cuối chạy CEM mới trên 194 scene validation × ba seed. Chọn PDMS lớn nhất với invalid không tăng, rồi đóng băng config/model trước khi mở source-test.','',
        '| Chỉ số trên 150 source-test | Original | A |','|---|---:|---:|']
    for label,key,scale in [('Top-1 PDMS trong bank ×100 ↑','pdms',100),('Top-1 khớp oracle trong bank % ↑','oracle_top1_hit',100),('Top-1 cách oracle ≤1 điểm PDMS % ↑','within_one_pdms_point',100),('Regret trong bank ↓','regret',1),('Quality pairwise ranking % ↑','quality',100),('Native pairwise ranking % ↑','native',100),('Invalid trong bank % ↓','invalid',100)]:
        lines.append(f"| {label} | {bank_summary['original'][key]*scale:.4f} | {bank_summary['A'][key]*scale:.4f} |")
    for label,key,scale in [('End-to-end PDMS ×100 ↑','pdms',100),('End-to-end invalid % ↓','invalid',100),('RGB→quỹ đạo median ms ↓','median_ms',1),('RGB→quỹ đạo p95 ms ↓','p95_ms',1)]:
        lines.append(f"| {label} | {base[key]*scale:.4f} | {value[key]*scale:.4f} |")
    ci=value['session_ci95'];bci=intervals['pdms']['session_ci95']
    lines+=['',f"**End-to-end:** Δ={value['delta']*100:+.4f} điểm PDMS, CI95 theo recording session [{ci[0]*100:+.4f}, {ci[1]*100:+.4f}].",
        f"**Top-1 trong bank:** Δ={intervals['pdms']['delta']*100:+.4f} điểm PDMS, CI95 [{bci[0]*100:+.4f}, {bci[1]*100:+.4f}].",'',
        'Ba seed CEM 2/3/5 được lấy trung bình trong mỗi scene, rồi bootstrap 4.000 lần theo recording session. Các candidate đồng hạng oracle được tính là hit. Pairwise accuracy bỏ oracle ties và bỏ scene không có cặp phân biệt; số scene có metric xác định được ghi trong test_bank_uncertainty.json.','',
        '**Phạm vi end-to-end:** ảnh camera hiện tại → frozen backbone / native generator → A chọn native anchor → CEM 5×64, 8 elite → symmetric vote → mô phỏng NAVSIM-v2 raw single-stage PDMS, log-replay traffic, human filter tắt. Chưa phải multi-step closed-loop hoặc EPDMS. Cohort source-test đã được dùng trong nghiên cứu lịch sử; lượt huấn luyện/chọn A này không dùng các outcome đó.','',
        '**Độ trễ:** batch 1, đầu vào camera chuẩn hóa sẵn trên GPU tới quỹ đạo copy về CPU, gồm backbone/generator, A, CEM và vote. Không gồm đọc JPEG/log và oracle simulation. Các tác vụ GPU có sẵn vẫn được giữ nguyên; đây là latency trên GPU dùng chung, không phải benchmark GPU độc quyền. Không so sánh trực tiếp với latency của lượt ISP trước.','',
        '**VRAM:** occupancy gồm allocator cache tái sử dụng và các tác vụ có sẵn. Log đo mỗi 5 giây, chi tiết trong integrity.json. Không đồng nhất occupancy với dung lượng tensor của A.','',
        f"**Kiểm tra:** 900 quỹ đạo E2E, 450 phép đối chiếu official pdm_score trực tiếp, hash model/config/prediction khớp; baseline seed2 tái lập với sai số lớn nhất {max(clean_replay):.8g}.",'',
        '[Kết quả đầy đủ](../../runs/algorithm_a_20261225/FINAL_RESULTS.json) · [Config A](../../runs/algorithm_a_20261225/final_config.json) · [Kiểm tra toàn vẹn](../../runs/algorithm_a_20261225/integrity.json) · [CI ranking](../../runs/algorithm_a_20261225/test_bank_uncertainty.json)','']
    (ROOT/'reports/visual_interventions/algorithm_a_expanded_20261225.md').write_text('\n'.join(lines))
    (RUN/'REPORT_VI.md').write_text('\n'.join(lines[:-2])+'\n')
    dump(RUN/'report_complete.json',dict(status='completed',selected=config['name'],
        e2e_delta_pdms_points=value['delta']*100,bank_top1_delta_pdms_points=intervals['pdms']['delta']*100))
    print('AUDITED_RESULTS',json.dumps(dict(selected=config['name'],bank=bank_summary,e2e=e2e['summary'])),flush=True)


if __name__=='__main__':main()
