"""
Script đơn giản để tạo dữ liệu training cho GPT-OSS 20B
"""

import json
from pathlib import Path

def create_training_data():
    """
    Tạo file dữ liệu training mẫu
    """
    
    # Dữ liệu mẫu - có thể chỉnh sửa hoặc thêm
    training_examples = [
        # Lập trình Python
        {
            "instruction": "Viết hàm Python tính giai thừa của một số",
            "output": """```python
def factorial(n):
    if n == 0 or n == 1:
        return 1
    else:
        return n * factorial(n - 1)

# Sử dụng
print(factorial(5))  # Output: 120
```"""
        },
        {
            "instruction": "Viết code Python đọc file CSV và in ra 5 dòng đầu",
            "output": """```python
import pandas as pd

# Đọc file CSV
df = pd.read_csv('data.csv')

# In 5 dòng đầu
print(df.head())
```"""
        },
        {
            "instruction": "Tạo class Python cho Student với các thuộc tính name, age, grade",
            "output": """```python
class Student:
    def __init__(self, name, age, grade):
        self.name = name
        self.age = age
        self.grade = grade
    
    def display_info(self):
        print(f"Tên: {self.name}")
        print(f"Tuổi: {self.age}")
        print(f"Điểm: {self.grade}")
    
    def is_passed(self):
        return self.grade >= 5.0

# Sử dụng
student = Student("Nguyễn Văn A", 18, 8.5)
student.display_info()
print(f"Đã đậu: {student.is_passed()}")
```"""
        },
        
        # Toán học
        {
            "instruction": "Giải phương trình bậc 2: x² - 5x + 6 = 0",
            "output": """Để giải phương trình bậc 2: x² - 5x + 6 = 0

Bước 1: Xác định a, b, c
a = 1, b = -5, c = 6

Bước 2: Tính delta (Δ)
Δ = b² - 4ac = (-5)² - 4(1)(6) = 25 - 24 = 1

Bước 3: Vì Δ > 0, phương trình có 2 nghiệm phân biệt
x₁ = (-b + √Δ) / (2a) = (5 + 1) / 2 = 3
x₂ = (-b - √Δ) / (2a) = (5 - 1) / 2 = 2

Vậy nghiệm của phương trình là: x = 2 hoặc x = 3"""
        },
        {
            "instruction": "Tính đạo hàm của hàm số f(x) = 3x² + 2x - 1",
            "output": """Đạo hàm của f(x) = 3x² + 2x - 1:

Áp dụng công thức đạo hàm cơ bản:
- (xⁿ)' = n·xⁿ⁻¹
- (c)' = 0 (với c là hằng số)

f'(x) = (3x²)' + (2x)' - (1)'
f'(x) = 3·2x + 2·1 - 0
f'(x) = 6x + 2

Vậy đạo hàm của hàm số là: f'(x) = 6x + 2"""
        },
        
        # Kiến thức tổng quát
        {
            "instruction": "Giải thích cách hoạt động của HTTP Protocol",
            "output": """HTTP (HyperText Transfer Protocol) là giao thức truyền tải siêu văn bản, hoạt động theo mô hình client-server:

**Cách hoạt động:**

1. **Client gửi request:**
   - Client (trình duyệt) gửi HTTP request đến server
   - Request bao gồm: method (GET, POST, PUT, DELETE), URL, headers, body

2. **Server xử lý:**
   - Server nhận request, xử lý yêu cầu
   - Truy vấn database, chạy logic nghiệp vụ

3. **Server trả về response:**
   - Response gồm: status code (200, 404, 500...), headers, body
   - Body chứa nội dung (HTML, JSON, XML...)

4. **Client nhận và hiển thị:**
   - Trình duyệt nhận response
   - Parse và hiển thị nội dung cho người dùng

**Đặc điểm:**
- Stateless: Mỗi request độc lập, không lưu trạng thái
- Port mặc định: 80 (HTTP), 443 (HTTPS)
- Methods phổ biến: GET (lấy), POST (tạo), PUT (cập nhật), DELETE (xóa)"""
        },
        {
            "instruction": "So sánh SQL và NoSQL",
            "output": """**SQL (Relational Database):**

Ưu điểm:
- Cấu trúc rõ ràng với schema cố định
- Hỗ trợ ACID transactions đầy đủ
- Dữ liệu có quan hệ phức tạp
- Chuẩn hóa tốt, tránh redundancy

Nhược điểm:
- Khó scale horizontal
- Schema cứng nhắc, khó thay đổi
- Performance giảm với dữ liệu lớn

Ví dụ: MySQL, PostgreSQL, SQL Server

**NoSQL (Non-Relational Database):**

Ưu điểm:
- Schema linh hoạt, dễ thay đổi
- Scale horizontal dễ dàng
- Performance cao với big data
- Phù hợp dữ liệu phi cấu trúc

Nhược điểm:
- Thiếu chuẩn hóa, có thể duplicate data
- ACID không đầy đủ (eventual consistency)
- Query phức tạp khó hơn

Ví dụ: MongoDB, Redis, Cassandra, DynamoDB

**Khi nào dùng:**
- SQL: Banking, ERP, dữ liệu có quan hệ chặt
- NoSQL: Social media, IoT, real-time analytics"""
        },
        
        # Tiếng Anh
        {
            "instruction": "Giải thích sự khác biệt giữa 'affect' và 'effect'",
            "output": """**Affect (động từ):** Tác động, ảnh hưởng đến
- Là động từ chỉ hành động gây ảnh hưởng
- Ví dụ: "The weather affects my mood." (Thời tiết ảnh hưởng đến tâm trạng tôi)

**Effect (danh từ):** Tác động, hiệu ứng, kết quả
- Là danh từ chỉ kết quả của một tác động
- Ví dụ: "The effect of the weather is noticeable." (Tác động của thời tiết rất rõ ràng)

**Mẹo nhớ:**
- **A**ffect = **A**ction (động từ - hành động)
- **E**ffect = **E**nd result (danh từ - kết quả)

**Ngoại lệ:**
- Effect cũng có thể là động từ (ít dùng): "to effect change" = tạo ra thay đổi
- Affect cũng có thể là danh từ (thuật ngữ tâm lý): diễn đạt cảm xúc

**Ví dụ kết hợp:**
"The new policy will affect employees and have a positive effect on productivity."
(Chính sách mới sẽ ảnh hưởng đến nhân viên và có tác động tích cực đến năng suất)"""
        },
        
        # Machine Learning
        {
            "instruction": "Giải thích thuật toán Gradient Descent",
            "output": """**Gradient Descent** là thuật toán tối ưu hóa quan trọng nhất trong Machine Learning, dùng để tìm minimum của hàm loss.

**Cách hoạt động:**

1. **Khởi tạo:** Bắt đầu với giá trị tham số ngẫu nhiên

2. **Tính gradient:** Tính đạo hàm của loss function theo từng tham số
   - Gradient chỉ hướng tăng nhanh nhất của hàm

3. **Update tham số:** Di chuyển ngược hướng gradient
   ```
   θ_new = θ_old - α × ∇L(θ)
   ```
   - α (learning rate): Kích thước bước nhảy
   - ∇L(θ): Gradient của loss

4. **Lặp lại:** Tiếp tục cho đến khi hội tụ

**Các biến thể:**

1. **Batch Gradient Descent:**
   - Dùng toàn bộ dataset mỗi iteration
   - Chậm nhưng chính xác

2. **Stochastic Gradient Descent (SGD):**
   - Dùng 1 sample mỗi iteration
   - Nhanh nhưng dao động nhiều

3. **Mini-batch Gradient Descent:**
   - Dùng một batch nhỏ (32-256 samples)
   - Cân bằng giữa tốc độ và độ chính xác
   - Phổ biến nhất

**Hyperparameters quan trọng:**
- Learning rate (α): 0.001, 0.01, 0.1
- Batch size: 32, 64, 128, 256
- Momentum: Giúp vượt qua local minima

**Ví dụ code:**
```python
for epoch in range(epochs):
    for batch in batches:
        # Forward pass
        predictions = model(batch.X)
        loss = loss_function(predictions, batch.y)
        
        # Backward pass
        gradients = compute_gradients(loss)
        
        # Update weights
        weights = weights - learning_rate * gradients
```"""
        },
    ]
    
    return training_examples


def save_jsonl(data, filename="training_data.jsonl"):
    """Lưu dữ liệu dạng JSONL (mỗi dòng là 1 JSON object)"""
    with open(filename, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    print(f"✅ Đã lưu {len(data)} samples vào {filename}")


def save_json(data, filename="training_data.json"):
    """Lưu dữ liệu dạng JSON array"""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"✅ Đã lưu {len(data)} samples vào {filename}")


def add_custom_data(filename="training_data.jsonl"):
    """
    Thêm dữ liệu training tùy chỉnh
    """
    print("\n📝 THÊM DỮ LIỆU TRAINING TÙY CHỈNH")
    print("="*60)
    print("Nhập 'done' để kết thúc\n")
    
    data = []
    
    while True:
        instruction = input("📌 Instruction (câu hỏi/yêu cầu): ").strip()
        if instruction.lower() == 'done':
            break
        
        if not instruction:
            continue
        
        print("💬 Output (câu trả lời - nhấn Enter 2 lần để kết thúc):")
        output_lines = []
        while True:
            line = input()
            if line == "" and len(output_lines) > 0 and output_lines[-1] == "":
                break
            output_lines.append(line)
        
        output = "\n".join(output_lines[:-1])  # Bỏ dòng trống cuối
        
        if output:
            data.append({
                "instruction": instruction,
                "output": output
            })
            print(f"✅ Đã thêm sample #{len(data)}\n")
    
    if data:
        # Lưu vào file
        existing_data = []
        if Path(filename).exists():
            with open(filename, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        existing_data.append(json.loads(line))
        
        all_data = existing_data + data
        save_jsonl(all_data, filename)
        print(f"\n🎉 Tổng cộng có {len(all_data)} samples!")
    else:
        print("\n⚠️  Không có dữ liệu mới nào được thêm")


if __name__ == "__main__":
    print("🚀 TẠO DỮ LIỆU TRAINING CHO GPT-OSS 20B")
    print("="*60)
    print()
    print("Chọn chức năng:")
    print("1. Tạo file mẫu với dữ liệu có sẵn")
    print("2. Thêm dữ liệu tùy chỉnh")
    print("3. Cả hai")
    print()
    
    choice = input("Lựa chọn (1/2/3): ").strip()
    
    if choice in ['1', '3']:
        print("\n📦 Tạo dữ liệu mẫu...")
        sample_data = create_training_data()
        save_jsonl(sample_data, "training_data.jsonl")
        save_json(sample_data, "training_data.json")
        
        print("\n📊 Thống kê:")
        print(f"  - Lập trình: 3 samples")
        print(f"  - Toán học: 2 samples")
        print(f"  - Kiến thức chung: 2 samples")
        print(f"  - Tiếng Anh: 1 sample")
        print(f"  - Machine Learning: 1 sample")
        print(f"  TỔNG: {len(sample_data)} samples")
    
    if choice in ['2', '3']:
        print()
        add_custom_data()
    
    print("\n" + "="*60)
    print("🎯 HƯỚNG DẪN SỬ DỤNG")
    print("="*60)
    print("""
📁 File đã tạo:
   - training_data.jsonl: Format JSONL (khuyến nghị)
   - training_data.json: Format JSON array

📝 Format dữ liệu:
   {
       "instruction": "Câu hỏi hoặc yêu cầu",
       "output": "Câu trả lời hoặc kết quả mong muốn"
   }

💡 Tips:
   - Mỗi sample nên rõ ràng và cụ thể
   - Đa dạng hóa dữ liệu để model học tốt hơn
   - Độ dài mỗi sample nên < 2000 tokens
   - Cần ít nhất 50-100 samples để fine-tune tốt
   - 1000+ samples cho kết quả tốt nhất

🚀 Bước tiếp theo:
   Chạy: python finetune_gpt_oss_20b.py
   
📚 Thêm dữ liệu:
   - Chỉnh sửa trực tiếp file .jsonl
   - Hoặc chạy lại script này với option 2
   - Import từ CSV/Excel với pandas
""")
