# Artifact snapshot và tái lập

Snapshot này lưu báo cáo và experiment code của các run ngày09/12 và11/12/2026, cập nhật ngày11/12/2026. Không tự động chạy lại GPU workload khi kiểm tra báo cáo.

## Phạm vi Git và dữ liệu local

Git lưu experiment source (`experiments/`), scene manifest, reports, configurations, numerical JSON/CSV, audit metadata và các biểu đồ tổng hợp và case diagnostics của proposal ban đầu/vòng11/12. [artifact_manifest.json](../metadata/artifact_manifest.json) ghi SHA256/kích thước của từng file được chọn vào snapshot; chính manifest không tự hash. Các đường dẫn trong manifest tính từ repo root.

Raw images/logs/maps, candidate banks, NPZ predictions, learned checkpoints, cached features, runtime logs và external source checkouts vẫn ở `/mnt/data/thanhpv/CV-AD`. Metadata các artifact chỉ lưu local ở [local_artifacts.json](../metadata/local_artifacts.json), gồm đường dẫn/kích thước, không phải bản sao các file. Dữ liệu/checkpoint chỉ có trong local inventory không thể khôi phục từ Git. Không xóa hoặc thay đổi các artifact đó khi tạo snapshot.

`runs/toad_visual_grounding_20261209_0143` là input/cache cũ dùng bởi một số pipeline, không phải nguồn nhãn canonical để kết luận. Chỉ hai run canonical `toad_visual_grounding_20261209_0143_v2` và `cv_deep_20261209` được lưu numerical reports. Các thư mục quarantine/invalid labels/fork float32 và gradient pilot/full pooled results không phải bằng chứng hợp lệ. Một số report lịch sử vẫn trỏ tới file chỉ có local hoặc trạng thái đang chạy tại thời điểm viết; đọc [tổng hợp](research_synthesis.md) để biết kết luận sau xác nhận.

## Môi trường và upstream

Môi trường đã dùng: Python3.10.12, PyTorch2.8.0+cu128, CUDA12.8, NumPy1.26.4, GPU H10080GB; chi tiết ở [environment.txt](../../runs/toad_visual_grounding_20261209_0143_v2/environment.txt). Giữ NumPy canonical để tránh lỗi pseudoinverse của môi trường cũ.

Các repo upstream có remote/commit chính xác trong [upstream_revisions.json](../metadata/upstream_revisions.json). Checkout từng repo vào đúng tên thư mục ở root, ví dụ:

```bash
git clone https://github.com/valeoai/TOAD.git TOAD
git -C TOAD checkout cfa88e008080d0799b2859b5935c257048ec0adf
```

Làm tương tự cho GTRS, SparseDriveV2 và NAVSIM-official theo manifest. Các tracked checkout không có sửa đổi lúc snapshot. Cần cài dependencies/build CUDA ops theo từng upstream, cung cấp checkpoints đúng hash trong environment audit và dataset/maps theo quyền truy cập hiện có. Đây không phải container/environment lock hoàn chỉnh; không cam kết fresh clone chạy được nếu thiếu các thành phần ngoài Git.

Nhiều script hardcode `/mnt/data/thanhpv/CV-AD` và environment `/home/thanhpv/autonomous driving/planwam-env/bin/python`; đổi các đường dẫn này nếu chuyển máy. `experiments/env.sh` đặt thêm `evaluator_deps310`, `deps` và map root. Không dùng số Slurm allocation cũ để launch lại: chúng đã kết thúc.

## Kiểm tra snapshot không dùng GPU

Từ root, kiểm tra hash của các file committed:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path
manifest = json.loads(Path('reports/artifact_manifest.json').read_text())
for item in manifest['files']:
    p = Path(item['path'])
    assert p.stat().st_size == item['bytes'], p
    assert hashlib.sha256(p.read_bytes()).hexdigest() == item['sha256'], p
print('Snapshot hashes passed:', len(manifest['files']))
PY
```

Bảng tổng hợp đọc từ metric/report artifacts, không khởi chạy training. `reports/snapshot_validation.json` ghi kiểm tra cú pháp Python/shell, parse JSON, đường dẫn liên kết chính và các số liệu chủ chốt tại thời điểm commit.

## Chạy lại trên máy thí nghiệm có đủ raw artifacts

```bash
cd /mnt/data/thanhpv/CV-AD
source experiments/env.sh
```

Các lệnh dưới đây có thể ghi lại reports/caches và cần resources phù hợp. Các pipeline overnight có timestamp/deadline cũ hardcode; phải đặt lịch/budget mới trước khi chạy lại toàn bộ, không chạy mù script supervisor.

- **Canonical proposal cycle:** `"$PY" experiments/v2_canonical.py`, các v2 launchers, `"$PY" experiments/evaluate_study.py`, `"$PY" experiments/report_study.py`. Input bank/log/checkpoint prerequisites theo [runbook](../../runs/toad_visual_grounding_20261209_0143_v2/runbook.md) và [protocol](../../runs/toad_visual_grounding_20261209_0143_v2/protocol.md). `experiments/audit_final.py` kiểm tra201 labelled IDs/577candidate, split disjointness, component recomposition, downstream traces và72initialheads, cần raw files local.
- **Deep CV:** các queue configs trong `runs/cv_deep_20261209/configs/` và entrypoints trong `experiments/cv_deep/`; không dùng `durable_master.py` với deadline cũ để kỳ vọng một run mới. Chẩn đoán gồm correspondence, object detection, KLT, token transport, controlled contrasts, feature/head factorial và risk-CEM.
- **Gradient:** `gradient_verified_pipeline.py` cho pooled probes và joint auxiliary sau context audit; `gradient_dense_pipeline.py`, `gradient_cv_rank.py`, `gradient_factorized.py` và `gradient_lora.py` cho các nhánh tương ứng. Khóa cohort/test và cập nhật deadline trước một run mới; không fit lại theo confirmation outcomes đã đọc. Các `*_report.py` dùng cached predictions/model metrics và có thể vẫn cần môi trường Torch/raw metadata.
- **Hai late-layer branches:** có đủ cached bank/oracle/images thì `"$PY" experiments/cv_deep/late_layer_interventions.py`, tiếp `"$PY" experiments/cv_deep/late_layer_finalize.py`. Script resume bằng cách bỏ qua scene NPZ đã có; để đo một implementation khác, dùng output directory mới thay vì trộn cache. Job template `late_layer_interventions.sbatch` là study cũ, cần chỉnh đường dẫn/resources nếu cần; không tự submit từ tài liệu này.

Các lệnh trên mô tả implementation đã chạy, không phải thông báo rằng đã chạy lại experiments khi tạo commit. Các prototype/pilot scripts được giữ để audit lịch sử; chỉ dùng numerical evidence verified/canonical như báo cáo tổng hợp chỉ rõ.


## Vòng follow-up11/12

[late_layer_v_gain_and_cem_audit.md](../late_layer_followup/late_layer_v_gain_and_cem_audit.md) tổng hợp post-LayerNorm V gain, residual recurrence, content/component controls, CEM search/footprint audit và optimizer-seed robustness. Artifacts ở `runs/cv_deep_20261209/late_layer_followup_20261211/`; cohort xác nhận mới ở `runs/cv_deep_20261209/late_confirm_20261211/`.

Primary của cohort mới đã khóa trong `PRECOMMIT.json`; `OUTCOME_OPENING.json` ghi SHA256 của tất cả140prediction files trước khi mở oracle. Các NPZ raw chỉ có tại máy. Diagnostic so native anchor được bổ sung sau outcomes, ghi rõ trong `RESULTS.json`, không thay primary gate. Các nguồn dữ liệu/figures được phân biệt trong artifact manifest.

Mã chính: `late_layer_followup.py`, `late_layer_followup_content.py`, `late_layer_followup_cem*.py`, `late_layer_followup_search_audit.py`, `late_layer_followup_footprint.py`, `late_layer_followup_multiseed.py`, `late_layer_followup_risk_audit.py`, `late_layer_followup_summary.py`. Các `late_layer_new_confirm_*.py` là workflow khóa lô140scene; script chứa deadline/job69879 của run đã thực hiện, cần allocation/budget mới nếu chạy lại. `fresh_drivor.py` có lock riêng cho cohort này để không ghi cache đồng thời với incremental worker. Không dùng lại label của cohort xác nhận để tune rồi gọi kết quả trên cùng cohort là held-out mới.
