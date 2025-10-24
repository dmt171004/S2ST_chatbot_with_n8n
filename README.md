Mục tiêu dự án

Xây dựng hệ thống Speech-to-Speech Translation (S2ST) theo mô hình cascade pipeline, bao gồm các bước:

ASR: Chuyển giọng nói thành văn bản (Whisper fine-tune).

Toxic Filter: Lọc bỏ hoặc thay thế nội dung nhạy cảm.

NMT: Dịch văn bản sang ngôn ngữ đích (sử dụng mô hình pretrained hoặc API).

TTS: Chuyển văn bản đã dịch thành giọng nói đầu ra.

n8n Workflow: Điều phối toàn bộ pipeline (Telegram bot giao tiếp đầu vào/ra).

Hệ thống được đóng gói dạng microservices bằng Docker, giúp dễ dàng triển khai, mở rộng và đánh giá từng module riêng biệt.



project_root/
├── services/
│   ├── asr_service/           # Fine-tuned Whisper model (Speech-to-Text)
│   ├── toxic_service/         # Toxic content filtering module
│   ├── nmt_service/           # Translation module (Pretrained or API)
│   ├── tts_service/           # Text-to-Speech synthesis
│
├── n8n_workflow/
│   ├── nodes/
│   └── telegram_workflow.json # n8n workflow cho pipeline Telegram Bot
│
├── notebooks/
│   ├── whisper_finetune.ipynb # Fine-tuning Whisper Medium v3
│   └── toxic_filter_eval.ipynb # Đánh giá hiệu suất bộ lọc nội dung
│
├── storage/
│   ├── input_audio/           # Lưu giọng nói đầu vào
│   └── output_audio/          # Xuất file giọng nói đầu ra
│
├── data/
│   ├── raw/                   # Dataset gốc (VIVOS, Common Voice,...)
│   └── processed/             # Dữ liệu đã xử lý, chia train/val
│
├── logs/
│   └── n8n.log                # Ghi log workflow hệ thống
│
├── .env                       # Cấu hình chung (API keys, port,...)
├── docker-compose.yml         # Khởi động toàn bộ hệ thống
└── README.md


| Thành phần             | Mô tả                                  | Vai trò                                        |
| ---------------------- | -------------------------------------- | ---------------------------------------------- |
| **services/**          | Chứa toàn bộ các microservice          | Giúp dễ dàng scale / deploy bằng Docker        |
| **asr_service/**       | Mô hình Whisper fine-tuned             | Là phần "core" của môn học                     |
| **toxic_service/**     | Bộ lọc nội dung nhạy cảm               | Dùng để làm sạch văn bản trung gian            |
| **nmt_service/**       | Dịch ngôn ngữ (pretrained hoặc API)    | Dễ thay thế mô hình dịch                       |
| **tts_service/**       | Text-to-Speech                         | Tạo giọng nói tự nhiên ở đầu ra                |
| **n8n_workflow/**      | Workflow pipeline bằng n8n             | Điều phối các module và giao tiếp với Telegram |
| **notebooks/**         | Notebook huấn luyện & đánh giá mô hình | Minh chứng quá trình nghiên cứu và fine-tune   |
| **storage/**           | File input/output cho demo             | Hỗ trợ test pipeline end-to-end                |
| **data/**              | Dữ liệu huấn luyện                     | Phân biệt rõ dữ liệu thô và dữ liệu xử lý      |
| **.env**               | Biến môi trường                        | Quản lý cấu hình, tránh hardcode               |
| **docker-compose.yml** | File cấu hình Docker multi-container   | `docker compose up` để chạy toàn hệ thống      |
| **README.md**          | Hướng dẫn dự án                        | Tài liệu chính cho người dùng và giảng viên    |
