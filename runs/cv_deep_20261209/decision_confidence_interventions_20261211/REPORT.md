# Confidence thay đổi khi làm mờ/làm sắc vùng ảnh
26 cảnh từ 26 log độc lập; model và trajectory giữ nguyên. Mỗi camera chia 2×3 vùng, biên mềm. Không dùng oracle để chọn vùng.
Potential = thay đổi tương đối khoảng cách điểm giữa top8 trajectory và trajectory đứng đầu. Chọn vùng bằng ±0.5, kiểm tra lại bằng mức khác; đây là độ ổn định theo liều, không phải tập kiểm định localization độc lập.

Can thiệp | response | đổi top1 % | ΔNOC (pp) | ΔDAC (pp) | ΔDDC (pp) | DAC MSE | quality % | regret ×100
---|---:|---:|---:|---:|---:|---:|---:|---:
clean | 0.0000 | 0.0 | 0.000 | 0.000 | 0.000 | 0.02245 | 61.75 | 2.98
dose_high_-0.25 | 0.9843 | 34.6 | 0.027 | 0.069 | 0.109 | 0.02181 | 61.66 | 3.00
dose_high_-1.0 | 10.6268 | 73.1 | 0.343 | 0.505 | 0.930 | 0.02458 | 59.39 | 3.15
dose_high_0.25 | 0.7142 | 34.6 | 0.015 | 0.050 | 0.077 | 0.02318 | 61.91 | 2.97
dose_high_1.0 | 2.2995 | 53.8 | 0.038 | 0.133 | 0.205 | 0.02469 | 61.74 | 3.46
dose_low_-0.25 | 0.0066 | 0.0 | 0.000 | 0.000 | 0.000 | 0.02246 | 61.76 | 2.98
dose_low_-1.0 | 0.0238 | 0.0 | 0.000 | 0.000 | 0.001 | 0.02245 | 61.75 | 2.98
dose_low_0.25 | 0.0032 | 0.0 | 0.000 | 0.000 | 0.000 | 0.02245 | 61.76 | 2.98
dose_low_1.0 | 0.0126 | 0.0 | 0.000 | 0.000 | 0.001 | 0.02245 | 61.76 | 2.98
dose_random_-0.25 | 0.0759 | 3.8 | 0.002 | 0.001 | 0.006 | 0.02250 | 61.76 | 2.98
dose_random_-1.0 | 0.6926 | 26.9 | 0.016 | 0.009 | 0.018 | 0.02296 | 61.04 | 3.05
dose_random_0.25 | 0.0787 | 3.8 | 0.002 | 0.001 | 0.006 | 0.02242 | 61.74 | 2.98
dose_random_1.0 | 0.3186 | 3.8 | 0.007 | 0.004 | 0.021 | 0.02235 | 61.74 | 2.98
global_-0.5 | 3.7734 | 65.4 | 0.170 | 0.267 | 0.586 | 0.02071 | 59.20 | 3.26
global_0.5 | 2.1971 | 50.0 | 0.038 | 0.131 | 0.198 | 0.02444 | 61.69 | 3.05
noop | 0.0002 | 0.0 | 0.000 | 0.000 | 0.000 | 0.02245 | 61.75 | 2.98
scale7_high_-0.5 | 2.0475 | 53.8 | 0.050 | 0.125 | 0.212 | 0.02036 | 61.40 | 2.96
scale7_high_0.5 | 1.1631 | 42.3 | 0.026 | 0.071 | 0.095 | 0.02372 | 61.66 | 2.96
scale7_low_-0.5 | 0.0108 | 0.0 | 0.000 | 0.000 | 0.001 | 0.02246 | 61.76 | 2.98
scale7_low_0.5 | 0.0078 | 0.0 | 0.000 | 0.000 | 0.001 | 0.02245 | 61.76 | 2.98
scale7_random_-0.5 | 0.1955 | 7.7 | 0.005 | 0.003 | 0.014 | 0.02253 | 61.75 | 3.04
scale7_random_0.5 | 0.2109 | 7.7 | 0.005 | 0.002 | 0.014 | 0.02240 | 61.74 | 2.98

## Tương tác
{
  "neighbor": {
    "score_nonadditivity": 0.7165899752799999,
    "NOC_nonadditivity": 0.00014071474568201945,
    "DAC_nonadditivity": 0.0005905491371567433,
    "DDC_nonadditivity": 0.0017377024946304469,
    "A_effect_sign_reversed": 0.10576923076923077
  },
  "cross_camera": {
    "score_nonadditivity": 0.16092200565000264,
    "NOC_nonadditivity": 1.638533117679449e-05,
    "DAC_nonadditivity": 2.6378422402418575e-05,
    "DDC_nonadditivity": 7.421100655427345e-05,
    "A_effect_sign_reversed": 0.019230769230769232
  }
}

Nonadditivity = f(A,B)−f(A,0)−f(0,B)+f(0,0). Báo trên score margin và xác suất từng head; hiệu ứng trên xác suất có thể gồm phi tuyến sigmoid. Đảo dấu = tác động của A lên margin top1/top2 đổi dấu khi B được can thiệp.

Vùng nhạy không đồng nghĩa vùng được hiểu đúng. So confidence change với NOC/DAC squared error, chất lượng ranking và regret để tách độ nhạy với hiệu quả. Sharpen chỉ tăng tương phản tần số cao, không tạo thêm chi tiết thật. Kết quả chỉ xác lập ảnh hưởng trong model trên ảnh can thiệp, chưa xác lập nguyên nhân vật lý hoặc tăng chất lượng chạy xe.
