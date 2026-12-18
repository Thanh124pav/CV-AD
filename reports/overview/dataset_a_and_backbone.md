# Dataset A và backbone policy dùng để sinh nhãn

## Dataset trên W&B

- Artifact: [`cv-ad-a-image-patch-actions:v2`](https://wandb.ai/hust_edu_vn/cv-ad-visual-interactions/artifacts/dataset/cv-ad-a-image-patch-actions/v2)
- Release bất biến bên trong artifact: `v1_2341c3c3b598`
- Quy mô: 900 cảnh, 3.600 ảnh RGB (4 camera/cảnh), 1.480.457 cấu hình can thiệp đã đo; tổng artifact khoảng 785 MB.
- Loader và hướng dẫn sử dụng: `dataset.py`, `LOCAL_TRAINING.md`, `README.md` trong artifact.

Một mẫu là một cảnh gồm bốn ảnh hiện tại đồng bộ: `CAM_F0`, `CAM_B0`, `CAM_L0`, `CAM_R0`. Ảnh được resize về 1148×672. Ảnh JPEG gốc được đóng gói trong artifact và tham chiếu bằng content hash.

## Train, validation và cách chia

| Split | Cảnh | Log | Recording session | Có quality supervision | Nhãn can thiệp | Nhãn giữ ảnh |
|---|---:|---:|---:|---:|---:|---:|
| Train | 681 | 227 | 88 | 623 | 546 | 77 |
| Validation | 219 | 73 | 39 | 194 | 184 | 10 |

900 cảnh gồm 150 cảnh development cũ và 750 cảnh train/validation từ đợt log độc lập. Chia theo recording session: session không xuất hiện ở cả hai split và session thuộc source-test bị loại. Chín cảnh source-train được chuyển sang validation để giữ session tách biệt. Đây **không phải stratified sampling** để cân bằng map, thời tiết, loại cảnh hoặc mức gain. Validation vẫn là development đã được dùng trong nghiên cứu trước, không phải test độc lập mới cho giải thuật A.

Loader mặc định chỉ trả các cảnh đủ bằng chứng quality: ít nhất 100 cặp trajectory OOC hợp lệ có PDMS khác nhau và không có mâu thuẫn lớn giữa các nhãn cấu hình trùng. Vì thế loader thấy 623 mẫu train và 194 mẫu validation; các cảnh còn lại vẫn có ảnh/metadata trong artifact nhưng bị loại khỏi supervised loader mặc định.

## Input → label

Input mặc định là **bốn ảnh RGB hiện tại**. Ego state, trajectory bank, ground-truth trajectory scores và các vùng được chọn theo độ nhạy không được đưa vào input của learner.

Label là một tập không thứ tự các patch: camera, bounding box và mức can thiệp `a ∈ [-1,1]`. Giá trị âm là blur, dương là unsharp mask, còn 0 là giữ nguyên ảnh. Một cảnh có thể có nhiều patch cùng lúc. Những patch trong cùng một cấu hình đầy đủ không chồng lấn.

Mỗi manifest `train.jsonl`/`val.jsonl` có một dòng cho mỗi cảnh, trỏ tới bốn ảnh, file nhãn JSON và file cấu hình NPZ. Nhãn JSON lưu:

- `best_measured`: cấu hình có quality cao nhất trong những cấu hình đã đo, sau các guard về regret, invalid và native accuracy.
- `recommended`: dùng cấu hình đó nếu gain đạt ít nhất 0,5 điểm phần trăm; nếu không thì dùng cấu hình identity (không sửa ảnh). Đây là quy tắc tạo nhãn, không phải policy A đã học.
- `oracle_near_optimal`: tối đa 16 cấu hình đầy đủ có quality nằm trong 0,5 điểm phần trăm so với cấu hình đo tốt nhất. Giữ chúng thành cấu hình thay thế nguyên vẹn; không xem nhãn patch của chúng là độc lập để trộn tùy ý.

NPZ lưu danh sách ROI, ma trận mức can thiệp cho từng cấu hình và các metric quality/native/regret/PDMS/invalid. 1.480.457 là số cấu hình teacher đã đo, **không phải** số mẫu ảnh độc lập; nhiều cấu hình thuộc cùng một cảnh và có tương quan.

## Ground truth đo điều gì và gain là bao nhiêu?

Teacher dùng OOC trajectory pairwise ranking accuracy: trong các cặp trajectory ngoài candidate gốc có PDMS khác nhau, scorer xếp đúng thứ tự tốt/xấu bao nhiêu lần. Gain là chênh lệch so với ảnh gốc, tính theo **điểm phần trăm**.

Trên 817 cảnh đủ supervision, `best_measured` tăng trung bình **4,62 điểm phần trăm**, median **2,40 điểm**. Nhãn `recommended` tăng trung bình **4,59 điểm**. Accuracy gốc trung bình là 60,12%; do đó 4,62 điểm tương ứng khoảng **7,68% tương đối** so với mức gốc. Một số cảnh riêng lẻ tăng 10–20 điểm hoặc hơn, nhưng 10–20 điểm không phải mức trung bình toàn dataset. Nhãn là best-measured trong ngân sách tìm kiếm từng cảnh, không phải tối ưu toàn cục.

Theo split, gain `recommended` trung bình là +4,44 điểm train (623 cảnh) và +5,06 điểm validation (194 cảnh). Các con số này là quality ranking trong bank cố định; không phải mức tăng PDMS của policy khi chạy closed-loop.

## Backbone policy sinh nhãn

Nhãn được tạo bằng **DrivoR NAVSIM v2 đóng băng**, cụ thể checkpoint `epoch_29_54.6.ckpt`, tải từ [release DrivoR/TOAD](https://github.com/valeoai/DrivoR/releases/download/Scaling/nav2_30_epochs_with_134k_simscale_85ktrain_54.6.pth). Checkpoint SHA-256:

```text
fecabf4cecae5dee09387f242f139280b13facfea51ab3697af9dd07ae3a1b71
```

Visual encoder là **DINOv2 ViT-S/14 Reg4** (`vit_small_patch14_reg4_dinov2.lvd142m`), SHA-256 của file encoder:

```text
dca70548ecd7b03ffba6172c4db403014511b5ee6073f9fca72ba9e6e602a25d
```

DrivoR scorer nhận ảnh cùng ego/history và chấm các trajectory. Với mỗi cảnh, trajectory candidate bank được giữ cố định giữa ảnh gốc và các cấu hình can thiệp; chỉ ảnh đầu vào scorer thay đổi khi đo tác động lên ranking. Learner của A mặc định chỉ nhận bốn ảnh, nên nhãn phản ánh một teacher có điều kiện theo ego và candidate bank mà learner không thấy. Cùng một ảnh có thể cần nhãn khác khi ego hoặc bank đổi.

Do đó đây là **teacher labels cho một scorer/backbone và một thiết lập bank cụ thể**, không phải ground truth semantic về vùng nào “quan trọng”, cũng không chứng minh DrivoR đã chọn hành động lái tốt hơn ngoài đời. Kết quả phải được xác nhận bằng test session độc lập và đánh giá downstream phù hợp trước khi tuyên bố cải thiện driving policy.

## Nguồn và giới hạn dữ liệu

Ảnh lấy từ OpenDriveLab/OpenScene tại revision `a76f840b65e972bc45e56c2adced897498e9a026`; xem license và yêu cầu attribution trong `README.md` của artifact. Dataset không chứa source-test labels. Checkpoint pretraining split chưa được xác minh độc lập; tách session của dataset này không chứng minh checkpoint chưa từng thấy các cảnh đó trong quá trình pretraining.
