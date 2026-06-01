# Hướng dẫn chạy dự án Recycling Robot RL (Topic 11)

Dự án này cài đặt hệ thống Reinforcement Learning (Q-Learning và SARSA) cho robot thu gom vật liệu tái chế có quản lý pin và khu vực tìm kiếm. Dưới đây là hướng dẫn chi tiết cách cài đặt môi trường và chạy các thành phần của dự án trên hệ điều hành Windows.

---

## 🗺️ Mô tả Môi trường

Robot di chuyển tuyến tính qua 4 khu vực: **A ↔ B ↔ C ↔ D**

| Khu vực | Vai trò | Xác suất tìm vật liệu |
|---|---|---|
| **A** | **Trạm sạc & Điểm hoàn thành nhiệm vụ** | **0.0 (không có rác)** |
| B | Khu vực tìm kiếm | 0.5 |
| C | Khu vực tìm kiếm (mật độ cao nhất) | 0.7 |
| D | Khu vực tìm kiếm | 0.4 |

> **Lưu ý quan trọng:** Khu vực A **không phải** khu vực tìm kiếm. Robot không bao giờ tìm thấy vật liệu tại A (xác suất = 0.0). A chỉ dùng để sạc pin và nộp rác hoàn thành nhiệm vụ. Robot **phải** học cách di chuyển ra B/C/D để tìm kiếm, sau đó quay về A để sạc pin hoặc hoàn thành nhiệm vụ.

---


## 📌 1. Chuẩn bị môi trường & Cài đặt thư viện

Để đảm bảo các thư viện (đặc biệt là Streamlit và Matplotlib) hoạt động chính xác trong môi trường Python của bạn, hãy mở terminal (PowerShell hoặc CMD) tại thư mục gốc của dự án (`D:\HMNC`) và chạy lệnh cài đặt:

```bash
pip install numpy matplotlib streamlit pyyaml pytest
```

---

## 🧪 2. Chạy bộ kiểm thử tự động (Unit Tests)

Dự án đi kèm với **31 bài kiểm thử** bao phủ toàn bộ logic di chuyển, mã hóa/giải mã trạng thái, cơ chế trừ pin, tính toán phần thưởng và thuật toán cập nhật.

Để chạy toàn bộ kiểm thử:
```bash
python -m pytest recycling_robot/tests/ -v
```

---

## 🏋️ 3. Huấn luyện tác tử (Training)

Chạy script huấn luyện để huấn luyện Q-Learning và SARSA trên Seed mặc định (Seed 42), kết quả Q-table và lịch sử phần thưởng sẽ được lưu lại dưới dạng file `.npy` trong thư mục `recycling_robot/reports/figures/`:

```bash
python -m recycling_robot.experiments.train
```

---

## 📊 4. Đánh giá chất lượng tác tử (Evaluation)

Chạy script đánh giá để chạy thử nghiệm so sánh 4 tác tử (Random, Heuristic, Q-Learning, SARSA) trên **10 Seeds ngẫu nhiên** khác nhau, mỗi seed chạy 100 episodes. Lệnh này sẽ in ra bảng so sánh hiệu năng cuối cùng (Tỷ lệ thành công, Tỷ lệ chết pin, Điểm thưởng trung bình):

```bash
python -m recycling_robot.experiments.evaluate
```

---

## 📈 5. Tạo biểu đồ trực quan tĩnh (Static Plots)

Sau khi đã chạy huấn luyện hoặc đánh giá, bạn có thể tạo toàn bộ các biểu đồ tĩnh (Đường cong học tập, bảng chính sách tối ưu, bản đồ nhiệt Q-value cực đại) dưới dạng ảnh `.png` lưu trong thư mục `recycling_robot/reports/figures/` bằng lệnh:

```bash
python -m recycling_robot.visualization.generate_static_plots
```

---

## 🎮 6. Khởi chạy Giao diện tương tác (Streamlit Dashboard)

Nếu lệnh gọi trực tiếp `streamlit run` gặp lỗi do biến môi trường Windows chưa được cấu hình, bạn hãy khởi chạy thông qua module Python bằng lệnh an toàn tuyệt đối dưới đây:

```bash
python -m streamlit run recycling_robot/visualization/dashboard/app.py
```

### Các tính năng trên Dashboard:
1. **Simulation (Mô phỏng)**: Xem robot di chuyển thực tế qua các khu vực A, B, C, D trực quan, theo dõi mức pin và giỏ chứa rác thay đổi theo thời gian thực (hỗ trợ Chạy từng bước `Step` hoặc Tự động chạy `Auto-play`).
2. **Q-Table & Policy (Bảng chính sách)**: Tra cứu chi tiết giá trị Q-value của trạng thái hiện tại và xem bảng phân tích hành động tối ưu cho toàn bộ 60 trạng thái.
3. **Learning Curves (Đồ thị học tập)**: Trực quan hóa điểm thưởng trung bình, tỷ lệ chết pin của Q-Learning và SARSA qua từng episode huấn luyện.
