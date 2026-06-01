# Cách Các Agent Chọn Hành Động (Action Selection Strategies)

Tài liệu này giải thích chi tiết cách thức mỗi agent trong hệ thống Recycling Robot đưa ra quyết định chọn hành động dựa trên trạng thái hiện tại của nó. Hệ thống hiện tại có 4 loại agent: Random, Heuristic, Q-Learning và SARSA.

---

## 1. Random Agent (`random_agent.py`)
Đúng như tên gọi, Random Agent chọn hành động một cách **ngẫu nhiên hoàn toàn** (uniformly at random) từ danh sách các hành động hợp lệ (valid actions) tại trạng thái hiện tại. 

- **Tiêu chí:** Không có bất kỳ logic hay chiến lược học máy nào. 
- **Mục đích:** Thường được dùng làm baseline (cơ sở) thấp nhất để so sánh hiệu suất với các agent thông minh hơn. Random Agent đảm bảo sẽ không bao giờ chọn một hành động không hợp lệ (ví dụ như đi sang trái khi đang ở ô ngoài cùng bên trái), nhưng ngoài điều đó ra, mọi hành động hợp lệ đều có xác suất được chọn bằng nhau.

---

## 2. Heuristic Agent (`heuristic_agent.py`)
Heuristic Agent không sử dụng máy học mà đưa ra quyết định dựa trên một tập hợp các **luật (rules) và điều kiện ưu tiên** được con người lập trình sẵn (hand-crafted rules). 

Mục tiêu của agent này là thực hiện một chu kỳ an toàn: sạc pin, đi tìm kiếm rác, và quay về. Cụ thể cách chọn hành động dựa trên vị trí:
- **Khi ở Trạm Sạc (Khu vực A):**
  - Nếu thùng rác đã đầy: Agent chọn hành động `WAIT` (chờ đợi) để kích hoạt phần thưởng thành công mà không tốn pin.
  - Nếu pin chưa đầy (< 4): Agent ưu tiên chọn `RECHARGE` (sạc pin).
  - Nếu pin đã đầy: Chọn `MOVE_RIGHT` để đi làm nhiệm vụ.
- **Khi ở Khu Vực Thu Gom (Khu vực B):**
  - Nếu thùng rác đầy: Agent lập tức chọn `MOVE_LEFT` để quay về A nhận thưởng.
  - Nếu pin còn nhiều (>= 3): Đủ an toàn để tìm kiếm, agent chọn `SEARCH`.
  - Nếu pin sắp hết (< 3): Không an toàn để tiếp tục, agent chọn `MOVE_LEFT` quay về A.
- **Nếu vô tình lọt vào khu C hoặc D:** Luôn luôn chọn `MOVE_LEFT` để quay về các khu vực an toàn hơn.

---

## 3. Q-Learning Agent (`q_learning.py`)
Q-Learning Agent là một agent học tăng cường (Reinforcement Learning). Nó chọn hành động dựa trên **chiến lược Epsilon-Greedy**. 

- **Epsilon-Greedy:** Ở mỗi bước, agent sẽ "tung đồng xu" với xác suất là `epsilon` ($\epsilon$):
  - **Khám phá (Exploration):** Với xác suất $\epsilon$, agent sẽ chọn ngẫu nhiên một hành động trong số các hành động hợp lệ. Việc này giúp agent tìm ra những chiến lược mới có thể tốt hơn trong tương lai.
  - **Khai thác (Exploitation):** Với xác suất $1 - \epsilon$, agent sẽ chọn hành động tốt nhất hiện tại. Nó sẽ nhìn vào Bảng Q (Q-Table) và chọn hành động có **giá trị Q (Q-value) cao nhất** tại trạng thái hiện tại. Nếu có nhiều hành động có cùng giá trị Q cao nhất, nó sẽ chọn ngẫu nhiên giữa các hành động đó.
- Trong quá trình huấn luyện, giá trị $\epsilon$ sẽ được giảm dần (decay). Ban đầu agent ưu tiên khám phá nhiều (chọn ngẫu nhiên), sau đó sẽ ưu tiên khai thác nhiều hơn khi bảng Q đã dần chính xác.

*(Ghi chú: Đây là thuật toán Off-Policy, nghĩa là trong lúc học (update), nó luôn giả định sẽ cập nhật giá trị Q dựa trên hành động tốt nhất của trạng thái tiếp theo, không quan trọng hành động thực tế tiếp theo là gì).*

---

## 4. SARSA Agent (`sarsa.py`)
SARSA Agent cũng là một agent học tăng cường và **cách thức chọn hành động của nó giống y hệt Q-Learning Agent**, tức là nó cũng sử dụng chiến lược **Epsilon-Greedy**.

- Nó vẫn sử dụng xác suất $\epsilon$ để quyết định xem nên khám phá ngẫu nhiên hay khai thác hành động có giá trị Q cao nhất trong bảng Q của nó.
- **Sự khác biệt so với Q-Learning** không nằm ở cách "chọn" hành động, mà nằm ở cách nó "học" (cập nhật bảng Q). SARSA là thuật toán On-Policy, khi tính toán để cập nhật Q-Table, nó dùng chính hành động tiếp theo mà thuật toán Epsilon-Greedy vừa chọn ra thay vì lấy hành động có giá trị Q cao nhất một cách tuyệt đối như Q-Learning.

Nhờ khác biệt trong cách học, dù cùng chọn hành động bằng Epsilon-Greedy, bảng Q của SARSA thường có xu hướng hội tụ về các chiến lược "an toàn" hơn so với Q-Learning, điều này sẽ ảnh hưởng đến quyết định khai thác của nó.
