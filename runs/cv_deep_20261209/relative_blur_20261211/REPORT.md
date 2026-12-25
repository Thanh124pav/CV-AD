# Giữ nguyên pattern quan trọng, làm mờ tín hiệu cạnh tranh

12 log phát triển chọn cấu hình; 103 cảnh từ14 log khác đánh giá cấu hình cố định. Đây là log đã được dùng trong các nghiên cứu trước, không phải holdout mới. Tập trajectory, ego và trọng số giữ nguyên. Vùng được giữ có pixel nội thất nguyên vẹn; biên8px feather. Không sharpen ảnh.

Method | split | scenes/logs | quality % | OOC % | native % | regret ×100 | DAC MSE
---|---|---|---:|---:|---:|---:|---:
keep_random_k4_s3_b0.5 | development | 12/12 | 63.31 | 77.02 | 69.02 | 4.63 | 0.01289
keep_low_k4_s3_b0.5 | development | 12/12 | 63.18 | 77.29 | 68.46 | 4.51 | 0.01238
global_s3_b0.5 | development | 12/12 | 63.21 | 77.31 | 68.47 | 4.51 | 0.01228
clean | development | 12/12 | 67.10 | 79.02 | 70.39 | 3.76 | 0.01394
keep_high_k4_s3_b0.5 | development | 12/12 | 67.35 | 79.72 | 70.39 | 3.70 | 0.01434
keep_random_k4_s3_b0.5 | confirmation | 103/14 | 50.45 | 65.37 | 57.03 | 7.93 | 0.04929
keep_low_k4_s3_b0.5 | confirmation | 103/14 | 50.21 | 65.22 | 57.10 | 7.96 | 0.04896
global_s3_b0.5 | confirmation | 103/14 | 50.19 | 65.22 | 57.11 | 7.95 | 0.04894
clean | confirmation | 103/14 | 51.21 | 65.98 | 58.20 | 8.87 | 0.04494
keep_high_k4_s3_b0.5 | confirmation | 103/14 | 51.07 | 65.88 | 58.11 | 8.85 | 0.04497

## Cấu hình chọn trên development
{
  "keep": "keep_high_k4_s3_b0.5",
  "pair": "clean"
}

## Chênh lệch confirmation và CI95% bootstrap theo log
{
  "keep_high_k4_s3_b0.5_vs_clean": {
    "ooc": {
      "delta": -0.0010070305845685196,
      "ci95": [
        -0.004346331598987532,
        0.002724081053772004
      ],
      "scenes": 100,
      "logs": 14
    },
    "quality": {
      "delta": -0.0014245472699632178,
      "ci95": [
        -0.004589507604053198,
        0.0018131577707544374
      ],
      "scenes": 96,
      "logs": 14
    },
    "native": {
      "delta": -0.0009031053153340532,
      "ci95": [
        -0.006201466286195116,
        0.004936824109747795
      ],
      "scenes": 100,
      "logs": 14
    },
    "regret": {
      "delta": -0.0002330794010640591,
      "ci95": [
        -0.004033416702915444,
        0.0031006195361983017
      ],
      "scenes": 103,
      "logs": 14
    },
    "zero": {
      "delta": 0.0,
      "ci95": [
        0.0,
        0.0
      ],
      "scenes": 103,
      "logs": 14
    },
    "order_flip": {
      "delta": 0.03020855704994766,
      "ci95": [
        0.02613688158073034,
        0.03496875805417676
      ],
      "scenes": 103,
      "logs": 14
    }
  },
  "keep_high_k4_s3_b0.5_vs_global_s3_b0.5": {
    "ooc": {
      "delta": 0.006657092849824036,
      "ci95": [
        0.0010503659395033832,
        0.013003154084090054
      ],
      "scenes": 100,
      "logs": 14
    },
    "quality": {
      "delta": 0.008806817572377399,
      "ci95": [
        0.002400389238729304,
        0.01575834761724407
      ],
      "scenes": 96,
      "logs": 14
    },
    "native": {
      "delta": 0.010001768605482323,
      "ci95": [
        -0.002359188754344704,
        0.02204634118984987
      ],
      "scenes": 100,
      "logs": 14
    },
    "regret": {
      "delta": 0.009030042078290201,
      "ci95": [
        -0.001399894950457431,
        0.02280889045856384
      ],
      "scenes": 103,
      "logs": 14
    },
    "zero": {
      "delta": 0.019417475728155338,
      "ci95": [
        0.0,
        0.045871559633027525
      ],
      "scenes": 103,
      "logs": 14
    },
    "order_flip": {
      "delta": -0.028184727019475615,
      "ci95": [
        -0.03769205151905482,
        -0.018292285754581465
      ],
      "scenes": 103,
      "logs": 14
    }
  },
  "keep_high_k4_s3_b0.5_vs_keep_low_k4_s3_b0.5": {
    "ooc": {
      "delta": 0.006591164657858144,
      "ci95": [
        0.0009582355916194583,
        0.012833024341503428
      ],
      "scenes": 100,
      "logs": 14
    },
    "quality": {
      "delta": 0.008611157348628672,
      "ci95": [
        0.002148244124328613,
        0.015608045410480694
      ],
      "scenes": 96,
      "logs": 14
    },
    "native": {
      "delta": 0.01006299407929642,
      "ci95": [
        -0.0022655853403602422,
        0.022127615402285004
      ],
      "scenes": 100,
      "logs": 14
    },
    "regret": {
      "delta": 0.008900404709839552,
      "ci95": [
        -0.0016109190006546893,
        0.02273504242056076
      ],
      "scenes": 103,
      "logs": 14
    },
    "zero": {
      "delta": 0.019417475728155338,
      "ci95": [
        0.0,
        0.045871559633027525
      ],
      "scenes": 103,
      "logs": 14
    },
    "order_flip": {
      "delta": -0.027974175424158074,
      "ci95": [
        -0.03747394436554112,
        -0.01808664681217625
      ],
      "scenes": 103,
      "logs": 14
    }
  },
  "keep_high_k4_s3_b0.5_vs_keep_random_k4_s3_b0.5": {
    "ooc": {
      "delta": 0.00513970344298386,
      "ci95": [
        -0.0008883807307600759,
        0.012375450717032528
      ],
      "scenes": 100,
      "logs": 14
    },
    "quality": {
      "delta": 0.006169806551141657,
      "ci95": [
        -0.0018355075618432608,
        0.015131579640461945
      ],
      "scenes": 96,
      "logs": 14
    },
    "native": {
      "delta": 0.010800565514262403,
      "ci95": [
        -0.00041076481504486795,
        0.02372500064757101
      ],
      "scenes": 100,
      "logs": 14
    },
    "regret": {
      "delta": 0.009171573439887183,
      "ci95": [
        -0.000987753744277107,
        0.02289745019797566
      ],
      "scenes": 103,
      "logs": 14
    },
    "zero": {
      "delta": 0.019417475728155338,
      "ci95": [
        0.0,
        0.045871559633027525
      ],
      "scenes": 103,
      "logs": 14
    },
    "order_flip": {
      "delta": -0.02850619116092012,
      "ci95": [
        -0.03855883047911394,
        -0.018943010905171326
      ],
      "scenes": 103,
      "logs": 14
    }
  }
}

Tăng độ nhạy, tăng confidence hay đổi top1 chưa tự là gain. Đọc quality accuracy và regret so baseline/đối chứng. Không điều chỉnh cấu hình sau khi đọc confirmation. Pixel vùng giữ nguyên và no-op phải có sai số đúng0. Các tương tác và best-case theo cảnh không được dùng để chọn cấu hình triển khai.
