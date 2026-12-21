# RepViT-BTS: ước lượng độ sâu từ một ảnh

> **Bản mới (v2.0.0): mô hình cuối của khóa luận.** Thử ngay trên điện thoại: https://phuocdien-repvit-bts-depth-demo.static.hf.space/
>
> Huấn luyện: tiền huấn luyện bằng nhãn giả từ Depth Anything V2-L (158.908 ảnh), tinh chỉnh trên NYU Depth V2 với CutDepth và drop path, seed 20261121.
> Tập test NYU Depth V2 (654 ảnh, một lượt): δ1 **0,9252**, AbsRel 0,0936, RMSE 0,3366 m (trung bình seed 21 và 22: δ1 0,9247). BTS DenseNet-161: δ1 0,8855.
> `infer.py` tải trọng số mới mặc định; bản ONNX và trọng số cũng có ở https://huggingface.co/PhuocDien/repvit-bts-depth. Bản v1.0.0 bên dưới vẫn giữ nguyên.


Mã suy luận chính thức cho mô hình **RepViT–BTS** trong bài báo

> **Investigating Lightweight Feature Extraction in BTS-Based Monocular Depth Estimation**
> Nguyễn Phước Điền, Nguyễn Hồng Tuyết Quỳnh, Nguyễn Ngọc Lễ
> Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp TP. Hồ Chí Minh (IUH)
> *Student Scientific Research Communication (SSRC), Volume II, 2026*

Kho mã này **chỉ** chứa phần suy luận: nạp checkpoint đã huấn luyện và dự đoán bản đồ độ sâu (đơn vị mét) từ một ảnh RGB.
Không có mã đọc dữ liệu, huấn luyện, danh sách chia tập hay quy trình đánh giá trên bộ dữ liệu.

| Ảnh vào (NYU Depth V2, tập kiểm thử) | Độ sâu dự đoán (lật ngang, thang màu tự động 0,90–2,07 m) |
|---|---|
| ![input](examples/nyu_bathroom_00045.jpg) | ![depth](examples/output/nyu_bathroom_00045_depth_color.png) |

Màu tối = gần, màu sáng = xa (bảng màu viridis).

## Mô hình

- **Bộ mã hóa:** RepViT-M1.5 (khởi tạo từ trọng số ImageNet-1k `repvit_m1_5.dist_450e_in1k` của timm), lấy năm bản đồ đặc trưng ở tỉ lệ 1/2–1/32 với 32, 64, 128, 256, 512 kênh. Dùng đồ thị chưa gộp nhánh (đúng như lúc huấn luyện và đánh giá).
- **Bộ giải mã:** BTS (DenseASPP với hệ số giãn 3, 6, 12, 18, 24 và các tầng dẫn hướng mặt phẳng cục bộ LPG ở tỉ lệ 1/8, 1/4, 1/2), số kênh kết nối tắt được điều chỉnh theo RepViT. Mẫu số của LPG được chặn dưới ở `1e-3` để mặt phẳng cục bộ không cắt độ sâu 0 (trùng với BTS gốc ở mọi điểm mẫu số > 1e-3).
- **Đầu ra:** `sigmoid × 10 m` (NYU Depth V2), cùng độ phân giải với ảnh vào.
- **Checkpoint phát hành:** cấu hình huấn luyện **B** của bài báo (AdamW, lô 16, ε = 1e-6, ảnh cắt 416×544, EMA 0,9998), trọng số **FINAL-EMA** ở bước 75.750, **seed 20261121**. Đây là checkpoint dùng cho hình minh họa định tính trên NYU trong bài.

### Chi phí (số liệu từ bài báo)

| | RepViT–BTS | BTS (DenseNet-161) |
|---|---|---|
| Số tham số | **25,45 M** (mã hóa 13,62 M + giải mã 11,84 M) | 47,00 M |
| MAC ở 416×544 | **54,12 GMAC** | 89,5 GMAC |
| Trung vị độ trễ, 480×640, một lượt | **62,08 ms** (p95 72,42 ms) | 85,97 ms |
| Trung vị độ trễ, 480×640, kèm lật ngang | 120,21 ms | – |

Độ trễ đo trên RTX 3060 Laptop, FP32, tắt TF32, lô 1 ảnh, tensor đã nằm sẵn trên GPU, 30 lượt làm nóng + 80 lượt đo, mô hình chưa gộp nhánh. MAC đếm bằng `torch.utils.flop_counter` (tích chập và nhân ma trận).

### Độ chính xác trên NYU Depth V2 (654 ảnh kiểm thử, Eigen crop, 1e-3–10 m)

| Mô hình / chế độ | δ1 ↑ | AbsRel ↓ | RMSE (m) ↓ |
|---|---|---|---|
| BTS DenseNet-161 (checkpoint công bố, chấm lại), lật ngang | 0,8863 | 0,1094 | 0,3901 |
| RepViT–BTS B, FINAL-EMA, lật ngang, trung bình 2 seed (kết quả chính của bài) | 0,8881 ± 0,0038 | 0,1089 ± 0,0017 | 0,3834 ± 0,0024 |
| **Checkpoint trong kho này** (seed 20261121), FINAL-EMA, lật ngang | 0,8855 | 0,1101 | 0,3851 |
| **Checkpoint trong kho này** (seed 20261121), FINAL-EMA, một lượt | 0,8842 | 0,1104 | 0,3873 |

Hai dòng cuối là số của riêng seed 20261121; chúng tôi đã chạy lại bằng đúng mã `infer.py` + tệp trọng số phát hành và khớp số đã ghi trong biên bản đánh giá (sai khác ≤ 1e-5).
Bài báo báo cáo trung bình ± độ lệch chuẩn của hai seed; chênh lệch giữa hai seed chỉ mang tính mô tả và không xác lập tính tương đương thống kê với BTS. Hai mô hình cũng dùng cấu hình huấn luyện khác nhau.

## Cài đặt

Yêu cầu Python 3.10+ (đã thử với Python 3.12).

```bash
git clone https://github.com/NguyenPhuocDien/repvit-bts-depth.git
cd repvit-bts-depth
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Muốn chạy trên GPU, cài bản `torch`/`torchvision` có CUDA phù hợp theo hướng dẫn tại <https://pytorch.org> trước, rồi cài các gói còn lại.

## Tải checkpoint

Tệp trọng số (chỉ `state_dict` để suy luận, không kèm trạng thái bộ tối ưu, FP32, ~103 MB) được đính kèm ở trang **Releases** của kho này:

| Tệp | SHA-256 |
|---|---|
| `repvit_bts_nyu_b_s20261121_ema.pth` | `1f97ffd272d6ce4436f0f06ee480d0c85dfbe43a48ce1f98bbc1896cc1b2f372` |

Đặt tệp vào `weights/repvit_bts_nyu_b_s20261121_ema.pth`. Nếu tệp chưa có, `infer.py` sẽ tự tải từ Release `v1.0.0`.
`infer.py` luôn kiểm tra SHA-256 trước khi nạp (bỏ qua bằng `--no-verify` chỉ khi bạn tin nguồn trọng số) và nạp `state_dict` ở chế độ `strict=True`.

```bash
# hoặc tải thủ công bằng GitHub CLI
gh release download v1.0.0 -R NguyenPhuocDien/repvit-bts-depth -p "*.pth" -D weights
```

## Chạy demo

```bash
python infer.py examples/nyu_bathroom_00045.jpg --flip-tta
```

Kết quả mong đợi (CPU, PyTorch 2.5.1):

```text
Loaded repvit_bts_nyu_b_s20261121_ema.pth (25.45 M parameters) on cpu | RepViT-BTS (RepViT-M1.5 + BTS), NYU Depth V2, config B, FINAL-EMA
nyu_bathroom_00045.jpg: 640x480 -> net 640x480, depth min/median/max = 0.819/1.486/2.252 m, ... ms (flip-TTA), colour scale 0.90-2.07 m -> outputs/nyu_bathroom_00045_depth_*.png
```

Mỗi ảnh vào tạo ra trong `--output-dir` (mặc định `outputs/`):

- `<tên>_depth_color.png`: ảnh màu để xem.
- `<tên>_depth_mm.png`: PNG 16-bit, giá trị = độ sâu tính bằng **milimét** (chia 1000 để ra mét).
- `<tên>_depth_m.npy` (khi thêm `--save-npy`): mảng float32, đơn vị mét.

Có thể truyền nhiều ảnh hoặc một thư mục: `python infer.py thu_muc_anh/ --device cuda`.

| Tùy chọn | Ý nghĩa |
|---|---|
| `--checkpoint PATH` | Tệp trọng số (mặc định `weights/repvit_bts_nyu_b_s20261121_ema.pth`). |
| `--flip-tta` | Lấy trung bình với dự đoán trên ảnh lật ngang (2 lượt suy luận), chế độ dùng cho kết quả chính trên NYU. |
| `--device` | `auto` (mặc định), `cpu`, `cuda`, `cuda:N`. |
| `--max-depth M` | Cận trên (m) để cắt giá trị và cho thang màu `fixed`; mặc định 10. Mạng luôn dự đoán trong khoảng (0, 10) m. |
| `--input-size HxW` | Kích thước đưa vào mạng, bội số của 32; mặc định `480x640` (khung hình NYU). `native` giữ kích thước ảnh (làm tròn tới bội số của 32). Độ sâu được nội suy về đúng kích thước ảnh gốc. |
| `--color-range auto\|fixed` | Thang màu theo phân vị 1–99 của từng ảnh (mặc định) hoặc cố định 0–`--max-depth` (như hình trong bài). |
| `--cmap` | Bảng màu matplotlib, mặc định `viridis`. |
| `--save-npy` | Lưu thêm độ sâu dạng float32. |
| `--no-verify` | Bỏ kiểm tra SHA-256. |

Ảnh 640×480 được đưa thẳng vào mạng không đổi kích thước; tiền xử lý (chia 255, chuẩn hóa ImageNet) và chế độ lật ngang giống hệt quy trình đã cho ra số liệu NYU trong bài.

### Dùng trong Python

```python
import torch
from PIL import Image
from infer import load_model, preprocess, predict, DEFAULT_CHECKPOINT

model, _ = load_model(DEFAULT_CHECKPOINT, "cpu")
x = preprocess(Image.open("examples/nyu_bathroom_00045.jpg").convert("RGB"), (480, 640))
depth_m = predict(model, x, flip_tta=True)[0, 0]   # torch.Tensor (480, 640), đơn vị mét
```

## Giới hạn

- Mô hình chỉ được huấn luyện trên **NYU Depth V2** (cảnh trong nhà, camera Kinect, khung 640×480, tiêu cự ≈ 518,9 px). Độ sâu dự đoán bị chặn trong **0–10 m**.
- Thang đo mét chỉ đáng tin với ảnh trong nhà có trường nhìn tương tự NYU. Với ảnh ngoài trời, ảnh có tỉ lệ khung hoặc tiêu cự khác, hoặc ảnh đã cắt/phóng to, giá trị tuyệt đối có thể sai lệch nhiều; hình dạng tương đối thường vẫn hợp lý.
- Ảnh không phải 4:3 bị co giãn về 480×640 theo mặc định; dùng `--input-size native` nếu muốn giữ tỉ lệ (kết quả ngoài miền huấn luyện).
- Kho này không gồm mô hình KITTI hay các mô hình so sánh khác trong bài báo.
- Đây là mã nghiên cứu, không dành cho ứng dụng an toàn (điều hướng robot, y tế, ...).

## Giấy phép

- Mã nguồn: **GPL-3.0-or-later** (xem `LICENSE`). Bộ giải mã được phát triển từ BTS (<https://github.com/cleinc/bts>, © 2019 Jin Han Lee, GPL-3.0-or-later), vì vậy kho này giữ cùng giấy phép.
- Bộ mã hóa RepViT được dựng qua thư viện [timm](https://github.com/huggingface/pytorch-image-models) (Apache-2.0); kiến trúc RepViT gốc: <https://github.com/THU-MIG/RepViT> (Apache-2.0). Apache-2.0 tương thích với GPL-3.0.
- Trọng số: huấn luyện trên NYU Depth V2, bộ mã hóa khởi tạo từ trọng số ImageNet-1k của timm. Người dùng cần tuân thủ điều khoản sử dụng của các bộ dữ liệu này; trọng số được cung cấp cho mục đích nghiên cứu.
- Ảnh ví dụ `examples/nyu_bathroom_00045.jpg` là ảnh đầu tiên trong danh sách kiểm thử chính thức của NYU Depth V2 (Silberman và cộng sự, ECCV 2012), chỉ dùng để minh họa.

## Trích dẫn

```bibtex
@inproceedings{nguyen2026repvitbts,
  title     = {Investigating Lightweight Feature Extraction in {BTS}-Based Monocular Depth Estimation},
  author    = {Nguyễn, Phước Điền and Nguyễn, Hồng Tuyết Quỳnh and Nguyễn, Ngọc Lễ},
  booktitle = {Student Scientific Research Communication (SSRC), Volume II},
  publisher = {Industrial University of Ho Chi Minh City},
  year      = {2026}
}
```

Vui lòng trích dẫn thêm BTS:

```bibtex
@article{lee2019big,
  title   = {From Big to Small: Multi-Scale Local Planar Guidance for Monocular Depth Estimation},
  author  = {Lee, Jin Han and Han, Myung-Kyu and Ko, Dong Wook and Suh, Il Hong},
  journal = {arXiv preprint arXiv:1907.10326},
  year    = {2019}
}
```

và RepViT:

```bibtex
@inproceedings{wang2024repvit,
  title     = {{RepViT}: Revisiting Mobile {CNN} From {ViT} Perspective},
  author    = {Wang, Ao and Chen, Hui and Lin, Zijia and Han, Jungong and Ding, Guiguang},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {15909--15920},
  doi       = {10.1109/CVPR52733.2024.01506},
  year      = {2024}
}
```

---

## English summary

Inference-only demo for **RepViT–BTS** from *"Investigating Lightweight Feature Extraction in BTS-Based Monocular Depth Estimation"* (SSRC, Volume II, 2026).
The model replaces the DenseNet-161 encoder of BTS with **RepViT-M1.5** and keeps the BTS decoder (DenseASPP + multi-scale local planar guidance, LPG denominator clamped at 1e-3): **25.45 M parameters, 54.12 GMAC at 416×544, 62.08 ms median single-pass latency at 480×640 on an RTX 3060 Laptop GPU** (paper numbers).

The released weights are training configuration **B**, **FINAL-EMA**, step 75,750, **seed 20261121**, trained on **NYU Depth V2** (indoor, metric depth 0–10 m).
With horizontal-flip TTA this checkpoint gives δ1 0.8855 / AbsRel 0.1101 / RMSE 0.3851 m on the 654-image NYU test set (Eigen crop); the paper's headline (two-seed mean) is δ1 0.8881 / AbsRel 0.1089 / RMSE 0.3834 m.

```bash
pip install -r requirements.txt
# weights: repvit_bts_nyu_b_s20261121_ema.pth from the v1.0.0 Release -> weights/ (auto-downloaded if missing)
python infer.py examples/nyu_bathroom_00045.jpg --flip-tta      # -> outputs/*_depth_color.png, *_depth_mm.png (uint16, mm)
```

SHA-256 of the weights: `1f97ffd272d6ce4436f0f06ee480d0c85dfbe43a48ce1f98bbc1896cc1b2f372` (verified by `infer.py`; strict `state_dict` loading).
Limitations: indoor NYU-like images only; absolute scale is unreliable for other cameras, fields of view or outdoor scenes. No training, dataset or evaluation code is included.
License: GPL-3.0-or-later (derived from BTS); RepViT/timm are Apache-2.0.
