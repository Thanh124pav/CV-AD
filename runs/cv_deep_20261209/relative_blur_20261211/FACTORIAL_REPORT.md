# Phân tích fail ở đâu khi giảm tín hiệu cạnh tranh

Phân tích hồi cứu trên26 cảnh quét đầy đủ. Không thay đổi lựa chọn cấu hình primary. 14 cảnh exploratory là một phần của103 confirmation; không gọi đây là kiểm định mới.

## Giữ quá ít vùng có thể làm mất tín hiệu cần thiết

Tập | số vùng giữ | blur nền | quality % | chênh lệch vs ảnh gốc (điểm %)
---|---:|---:|---:|---:
development | 1 | 0.5 | 65.27 | -1.83
development | 2 | 0.5 | 66.04 | -1.06
development | 4 | 0.5 | 67.35 | +0.25
exploratory14 | 1 | 0.5 | 57.80 | +0.51
exploratory14 | 2 | 0.5 | 57.86 | +0.57
exploratory14 | 4 | 0.5 | 57.58 | +0.28

![Số vùng cần giữ](figures/retained_count.png)

## Thay đổi tương quan blur A/B

![Factorial A/B](figures/factorial.png)

Các ô dùng ground truth để xem sensitivity của quality, không phải quy tắc lựa chọn khả dụng lúc inference. Một ô thắng trung bình trên14 cảnh không thay thế cấu hình đã khóa từ development.

## Nếu biết trước ground truth từng cảnh thì sao?

Số dưới là oracle-assisted upper bound: chọn cấu hình tốt nhất riêng từng cảnh sau khi nhìn nhãn. Nó có thiên lệch do thử nhiều cấu hình và không phải gain của một model đã học.
{
  "development/keep": {
    "scenes": 10,
    "mean_oracle_best_quality_gain": 0.03202114120811058,
    "mean_oracle_constrained_quality_gain": 0.023940333127302503,
    "scenes_constrained_gain_ge2pp": 3
  },
  "development/pair": {
    "scenes": 10,
    "mean_oracle_best_quality_gain": 0.0648255259766036,
    "mean_oracle_constrained_quality_gain": 0.06300734415842178,
    "scenes_constrained_gain_ge2pp": 5
  },
  "exploratory14/keep": {
    "scenes": 12,
    "mean_oracle_best_quality_gain": 0.044342797715449855,
    "mean_oracle_constrained_quality_gain": 0.036570082554833426,
    "scenes_constrained_gain_ge2pp": 6
  },
  "exploratory14/pair": {
    "scenes": 12,
    "mean_oracle_best_quality_gain": 0.10561765826498397,
    "mean_oracle_constrained_quality_gain": 0.07237394309680796,
    "scenes_constrained_gain_ge2pp": 9
  }
}

Constrained upper bound chỉ giữ cấu hình có regret không xấu hơn baseline và native accuracy giảm tối đa1 điểm % ở chính cảnh đó. Nếu upper bound lớn nhưng cấu hình cố định không gain, đây là động lực cho policy điều chỉnh theo scene; chưa có bằng chứng một regressor có thể đạt upper bound này.
