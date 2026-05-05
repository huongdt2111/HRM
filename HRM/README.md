# 🏢 TechAsians HR Model AI

**Hệ Thống Quản Lý Nhân Sự & Dự Báo Rủi Ro Nhân Sự với AI**

[![GitHub](https://img.shields.io/badge/GitHub-huongdt2111/HRM-blue?logo=github)](https://github.com/huongdt2111/HRM)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Active-success)

---

## 📋 Mục Lục

- [Giới Thiệu](#giới-thiệu)
- [Tính Năng Chính](#tính-năng-chính)
- [Tech Stack](#tech-stack)
- [Cấu Trúc Dự Án](#cấu-trúc-dự-án)
- [Installation](#installation)
- [Hướng Dẫn Sử Dụng](#hướng-dẫn-sử-dụng)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)

---

## 🎯 Giới Thiệu

TechAsians HR Model AI là một nền tảng quản lý nhân sự hiện đại kết hợp **Machine Learning** để:

✅ **Phân tích hiệu suất** - Đánh giá KPI và xếp loại nhân sự (Excellent/Good/Average/Risk)  
✅ **Dự báo rủi ro** - Cảnh báo sớm nhân sự có tiềm năng delay deadline  
✅ **Gợi ý phân công tối ưu** - AI-powered task assignment dựa trên kỹ năng & workload  
✅ **Phân cụm nhân sự** - Nhóm nhân sự theo năng lực (High Performer / Core Team / Growth Track)  
✅ **Quản lý workload** - Theo dõi công việc thực tế & phòng tránh overload  
✅ **Hỗ trợ quyết định** - Dashboard trực quan cho HR & PM  

---

## ⭐ Tính Năng Chính

### 📊 HR Dashboard
- Tóm tắt tổng quát (tổng nhân sự, KPI, Excellent rate, Risk count)
- Biểu đồ phân loại hiệu suất (Pie chart)
- KPI theo phòng ban (Bar chart)
- Phân tích Skill vs KPI (Scatter chart)
- Top performers & high-risk employees

### 👥 PM Dashboard
- **Task Assignment Mode**: Gợi ý phân công nhân sự tối ưu
  - Top candidates với điểm tương thích
  - Skill fit, Level fit, Success probability
  - Risk assessment
  
- **Risk Assessment Mode**: Đánh giá rủi ro toàn bộ nhân sự
  - Risk score & categorization (High/Medium/Low)
  - Workload analysis
  - KPI performance
  - Recommended actions

### 🤖 AI Task Analysis
- Form nhập thông tin task (tên, dự án, độ phức tạp, kỹ năng, deadline)
- AI gợi ý top candidates
- Chi tiết metrics & warnings
- Insight về độ phù hợp

### 👨‍💼 Employee Management
- Danh sách nhân sự với filter/search
- KPI, Workload, Risk tracking
- Cluster assignment
- Performance badges

### 🎯 Employee Clustering
- Phân nhóm theo 3 cụm: High Performer / Core Team / Growth Track
- Dựa trên: Skill score, KPI, Project rating, Experience
- Giúp HR identify talents & bottlenecks

---

## 🛠️ Tech Stack

### **Frontend**
- **Framework**: React 18.3 + TypeScript
- **Build Tool**: Vite 5.4
- **Styling**: Tailwind CSS 3.4 + Shadcn UI
- **State Management**: TanStack React Query 5.83
- **Charts**: Recharts 2.15
- **Routing**: React Router 6.30
- **Validation**: Zod 3.25
- **Package Manager**: Bun (or npm)

### **Backend**
- **Framework**: FastAPI (Python)
- **Server**: uvicorn
- **Data Processing**: pandas, numpy
- **Machine Learning**: scikit-learn
- **Data Storage**: CSV files
- **API**: REST + JSON

### **Machine Learning Models**
1. **Performance Model** (`perf_model.pkl`)
   - Algorithm: RandomForestClassifier
   - Output: Excellent / Good / Average / Risk

2. **Risk Model** (`risk_model.pkl`)
   - Algorithm: LogisticRegression
   - Output: Risk score (0-1)

3. **Assignment Model** (`assign_model.pkl`)
   - Algorithm: RandomForestClassifier
   - Output: Assignment score (0-1)

4. **Clustering Model** (`cluster_model.pkl`)
   - Algorithm: KMeans (3 clusters)
   - Output: High Performer / Core Team / Growth Track

---

## 📁 Cấu Trúc Dự Án

```
HRM/
├── ace-hr-assist/              # Main Frontend Application
│   ├── src/
│   │   ├── pages/              # Page components
│   │   │   ├── HRDashboard.tsx
│   │   │   ├── PMDashboard.tsx
│   │   │   ├── TaskInput.tsx
│   │   │   ├── Employees.tsx
│   │   │   ├── Clusters.tsx
│   │   │   └── ...
│   │   ├── components/         # React components
│   │   ├── lib/
│   │   │   └── api.ts          # API client
│   │   └── ...
│   ├── package.json
│   └── vite.config.ts
│
├── pixel-polish/               # Secondary Frontend (Risk Dashboard)
│   ├── src/
│   └── ...
│
├── backend/                    # FastAPI Backend
│   ├── app.py                  # Main application
│   └── requirements.txt        # Python dependencies
│
├── data/                       # CSV Data Files
│   ├── performance_dataset_vip.csv
│   ├── risk_dataset_vip.csv
│   ├── assignment_dataset_vip.csv
│   ├── employee_clusters_vip.csv
│   └── ...
│
├── model/                      # Pre-trained ML Models
│   ├── perf_model.pkl
│   ├── risk_model.pkl
│   ├── assign_model.pkl
│   └── cluster_model.pkl
│
├── .gitignore
├── PROJECT_DOCUMENTATION.md    # Detailed documentation
├── PROJECT_DOCUMENTATION.html  # HTML version
└── README.md                   # This file
```

---

## 🚀 Installation

### Prerequisites
- **Python** 3.8+ (for backend)
- **Node.js** 16+ (for frontend)
- **Git**
- **Bun** (optional, can use npm instead)

### Backend Setup

```bash
# 1. Navigate to backend
cd backend

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run server
uvicorn app:app --reload --port 8000
```

Server will run at: **http://localhost:8000**  
API Docs: **http://localhost:8000/docs**

### Frontend Setup (ace-hr-assist)

```bash
# 1. Navigate to frontend
cd ace-hr-assist

# 2. Install dependencies
bun install
# or: npm install

# 3. Run development server
bun run dev
# or: npm run dev
```

App will open at: **http://localhost:5173**

### Build for Production

```bash
# Frontend
bun run build
# or: npm run build

# Backend: Ready to deploy with uvicorn
```

---

## 📖 Hướng Dẫn Sử Dụng

### 1. HR Dashboard
1. Navigate to `/performance`
2. View summary stats (total employees, avg KPI, Excellent count, Risk count)
3. Analyze performance distribution charts
4. Check KPI by department
5. Identify top performers and at-risk employees

### 2. Task Assignment (PM)
1. Go to `/assign`
2. Select a task from the task list
3. View AI-recommended candidates
4. Sort by score, skill fit, level fit, success probability
5. Make assignment decision based on insights

### 3. Task Input & AI Analysis
1. Navigate to `/task-input`
2. Fill in task details:
   - Task name & project
   - Complexity level
   - Required skills
   - Estimated hours & deadline
3. System calculates and recommends best candidates
4. Review recommendations and make decision

### 4. Employee List
1. Go to `/employees`
2. Search by name or ID
3. Filter by department & level
4. View KPI, Workload, Risk %, Cluster, Performance
5. Identify issues and take action

### 5. Risk Assessment
1. Navigate to `/risk`
2. See all employees sorted by risk level
3. View risk reason & recommended action
4. Color-coded badges: Red (High), Orange (Medium), Green (Low)
5. Take preventive measures

### 6. Employee Clusters
1. Go to `/clusters`
2. View three employee groups:
   - **High Performer**: Top 33% by performance metrics
   - **Core Team**: Middle 33%
   - **Growth Track**: Bottom 33% (development potential)
3. Identify talent pool for promotions or mentoring

---

## 🔌 API Documentation

### Base URL
```
http://localhost:8000/api
```

### Endpoints

#### 1. Get All Employees
```
GET /employees
Response: EmployeeRecord[]
```

#### 2. HR Dashboard
```
GET /dashboard/hr
Response: {
  summary: { totalEmployees, avgKpi, excellent, risk },
  performanceDist: [],
  kpiByDept: [],
  employees: [],
  topRisk: EmployeeRecord,
  topEmployees: []
}
```

#### 3. PM Dashboard
```
GET /dashboard/pm?task_id=<optional>
Response: {
  summary: { openTasks, assigned, riskAlerts, teamUtilization },
  tasks: TaskCatalogItem[],
  recommendations: Recommendation[],
  riskData: EmployeeRecord[]
}
```

#### 4. Get Clusters
```
GET /clusters
Response: {
  groups: [{ name, count }],
  employees: EmployeeRecord[]
}
```

#### 5. Recommend Assignment
```
POST /recommend-assignment
Request: {
  title: string,
  project?: string,
  complexity: string,
  required_skill: string,
  min_level: string,
  deadline_days: number,
  estimated_hours: number,
  priority: string,
  department?: string,
  required_people: number,
  description?: string
}
Response: {
  recommendations: Recommendation[],
  insight: { topCandidate, averageSuccessScore }
}
```

#### 6. Admin Summary
```
GET /admin/summary
Response: {
  totalEmployees: number,
  departments: number,
  highRiskEmployees: number,
  tasks: number
}
```

---

## 📊 Data Schema

### Employee Record
```typescript
interface EmployeeRecord {
  id: string;
  name: string;
  role: string;
  department: string;
  level: string;           // Intern, Fresher, Junior, Middle, Senior, Lead, Manager
  experience: number;
  kpi: number;             // KPI percentage (0-100)
  skill: number;           // Skill score (0-100)
  workload: number;        // Workload percentage (%)
  risk: number;            // Risk score (0-1)
  cluster: string;         // High Performer, Core Team, Growth Track
  performance: string;     // Excellent, Good, Average, Risk
  avatar: string;          // Initials or avatar URL
}
```

### Recommendation Record
```typescript
interface Recommendation {
  id: string;
  name: string;
  score: number;           // Overall suitability (0-1)
  successProbability: number;
  skillOverlap: number;    // Skill match (0-1)
  levelFit: number;        // Level match (0-1)
  specialtyMatch?: number;
  departmentMatch?: number;
  workload: number;
  risk: number;
}
```

---

## 📝 Documentation

For detailed documentation, see:
- 📄 **[PROJECT_DOCUMENTATION.md](./PROJECT_DOCUMENTATION.md)** - Full technical documentation
- 🌐 **[PROJECT_DOCUMENTATION.html](./PROJECT_DOCUMENTATION.html)** - Interactive HTML version
- 📊 **[TechAsians_HR_Model_AI_Documentation.docx](./TechAsians_HR_Model_AI_Documentation.docx)** - Word document

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

### Development Workflow
1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 👨‍💻 Author

**Huong DT** - [@huongdt2111](https://github.com/huongdt2111)

---

## 🙏 Acknowledgments

- FastAPI & React communities
- scikit-learn for ML models
- Shadcn UI for beautiful components
- All contributors and users

---

## 📞 Support

For support or questions:
- Open an issue on GitHub
- Contact: [your-email@example.com]
- Documentation: See [PROJECT_DOCUMENTATION.md](./PROJECT_DOCUMENTATION.md)

---

## 🗓️ Last Updated

May 6, 2026

---

**⭐ If you find this project helpful, please star it on GitHub!**

```
git clone https://github.com/huongdt2111/HRM.git
cd HRM
# Follow installation instructions above
```
