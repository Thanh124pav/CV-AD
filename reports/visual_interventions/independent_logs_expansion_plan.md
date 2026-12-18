# Mở rộng sang log và phiên ghi hình mới

Loạt này đang chạy; chưa có kết quả gain mới. Mục tiêu là tăng số ảnh và phiên ghi hình cho CNN, đồng thời kiểm định lại trên dữ liệu thực sự mới.

## Dữ liệu đã chốt

300log/900cảnh thuộc108phiên ghi hình chưa dùng trong các thí nghiệm trước. Không chỉ loại log trùng tên: loại toàn bộ phiên có tiền tố ngàygiờ/xe giống phiên đã dùng; các đoạn trong cùng phiên không bị chia sang các tập khác nhau.

| Tập | Log | Phiên ghi hình | Cảnh | Cảnh full5^5 |
|---|---:|---:|---:|---:|
| train | 200 | 63 | 600 | 60 |
| val | 50 | 20 | 150 | 10 |
| test | 50 | 25 | 150 | 10 |

Test mới gồm23log officialnavtest (69cảnh) và27log từnavtrain được giữ riêng (81cảnh). Đây là session-heldout confirmation, không gọi toàn bộ là officialnavtest. Chỉ còn25log officialnavtest từ15phiên hoàn toàn chưa dùng trước bước chọn metadata; bổ sung các phiên navtrain mới giúp đạt50log test mà không phải lấy đoạn khác của phiên cũ.

Bootstrap kiểm định theo phiên ghi hình (5.000lần), không coi900cảnh hay các cấu hình ảnh là mẫu độc lập. Train200log chứa63phiên, không được ghi thành200chuyến ghi hình độc lập.

## Thí nghiệm sẽ chạy tự động

- Tất cả900cảnh: quét1.008cửa sổ56×56 trên4camera ởblur/sharpen±0,5; chọn5vùng không chồng lấn theo phản ứng scorer, không dùngoracle.
-355profile chung và355profile vùng ngẫu nhiên/cảnh. Đủ243tổ hợp3mức đóng với phép lấy tập con.
-80cảnh đã chọn bằng metadata:60train,10validation,10test có đủ3.125tổ hợp5mức vàquét toàn ảnh28×28. Không chạy lại14×14 để ưu tiên ngân sách cho log mới.
- Gán lại nhãn gain,tương tác riêng/cặp,bậc≥3 vàMöbius thuần bậc3/4/5 theo định nghĩa đã khóa.
- CNN+MLP với learningcurve30/100/200logtrain, mỗi mức3seed. AdditiveCNN200 vàdoseMLP200 làm đối chứng; tổng15lượt mô hình.
- Giữ kiến trúc,lossrank và ngưỡng của loạt trước; chọncheckpoint bằngvalidation, không nhìnGTtest. HGBgốc đã cógain được kiểm tra thêm dưới dạng mô hình đã cố định.

Learningcurve thực tế:

| Số logtrain | Số phiên tương ứng | Số cảnh |
|---|---:|---:|
| 30 | 30 | 90 |
| 100 | 63 | 300 |
| 200 | 63 | 600 |

100→200log thêm đoạn/cảnh trong cùng63phiên; nó không tăng số phiên độc lập.30→100log tăng cả số phiên. Báo cáo sẽ phân biệt hai hiệu ứng này.

## Độ đa dạng bản đồ

Map | Train(cảnh) | Validation | Test
---|---:|---:|---:
sg-one-north | 0 | 6 | 27
us-ma-boston | 48 | 54 | 45
us-nv-las-vegas-strip | 426 | 45 | 54
us-pa-pittsburgh-hazelwood | 126 | 45 | 24

Việc loại toàn bộ phiên cũ làm train mới không cònSingapore, trong khivalidation/test cóSingapore. Đây là dịch chuyển miền có thật cần báo rõ; không thay test hoặc đưa phiên cũ vào train sau khi xem kết quả. So sánh thành phố trong/ngoài train sẽ là phân tích phụ, không thay chỉ tiêu chính.

## Khóa kiểm định trước khi chạy

Primary: CNN joint200, ensemble 3 seed so với ảnh gốc, dùng cùng243profileternary/cảnh. Gain đòi hỏi quality accuracy tăng≥0,5pp, CI95% thấp>0, đồng thời giữ các biên native/regret/invalid đã ghi trongPRECOMMIT.json. HGB frozen dùng355profile nên không được coi là ablation cùng ngân sách vớiCNN.

Chỉ mởoracle test sau khi toàn bộ150file dự đoán, lựa chọncheckpoint vàhash đã lưu. Các nhãnGT không làinput củaCNN hoặc runtimeguard. Learningcurve vàcác mô hình phụ không được dùng để đổi primary sau khi xemtest. Basecheckpoint pretraining split vẫn cần xác minh; đây là dữ liệu chưa dùng cho các nghiên cứu can thiệp/selector, không tự chứng minhbackbone chưa thấy ảnh.

## Chạy và tái lập

GPU hiện tại:70159. Job70186 đã xếp phụ thuộc sau70159, tối đa12giờ. Mọi bước cócheckpoint theo cảnh; pipeline vàtải dữ liệu chạy trongSlurm. Việc được cấpGPU ngay ở jobtiếp theo còn phụ thuộc lịch cụm.

Thư mục: `runs/cv_deep_20261209/independent_logs_20261213/`.

- `data/manifest.json`, `manifest_sha256.json`, `EXCLUSIONS.json`, `COHORT_AUDIT.json`: mẫu,phiênvàkiểm tra không trùng.
- `PRECOMMIT.json`, `PRECOMMIT_SHA256.json`: phương pháp,chỉ tiêu,điều kiện gain vàcổng đóng test.
- `code_v1/`, `CODE_SNAPSHOT.json`, `BASE_MODEL_HASHES.json`, `FROZEN_BASELINE_HASHES.json`: mãvàhash.
- `INTEGRATION_SMOKE.json`: đã qua metrics,nhãn,cropảnh,train/reloadCNN,identity trên3logTRAINcũ riêng; không dùngGTtestmới.
- `pipeline_status.json`, `gpu_status.json`, `RUN_SUMMARY.json`, cáclog: tiến độ thực tế.
- Khi có kết quả: `RESULTS.json`, `PRIMARY_DONE.json`, `ALL_LABELS_DONE.json`, `STUDY_DONE.json` và `reports/independent_logs_expansion_results.md`.

Không xóa kết quả âm, không giảm mẫu âm thầm. Rawscore,logit,profile vànhãn được giữ. Đây vẫn là đánh giá ranking/rawsingle-stagePDMS trêncandidatebank, chưa phải closedloop.

HGB gốc và CNN mới có lịch sử dữ liệu train và đầu vào khác nhau; so sánh này không cô lập riêng ảnh hưởng của kiến trúc.
