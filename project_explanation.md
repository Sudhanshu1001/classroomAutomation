# AI-Powered Classroom Automation System

Welcome to the **Classroom Automation System**! This project uses Artificial Intelligence (specifically, computer vision) to create a "smart" classroom that automates attendance and saves energy by managing appliances intelligently.

Here is a visual overview of what the system does:

![Smart Classroom Overview](C:\Users\SUDHANSHU SINGH\.gemini\antigravity\brain\37e8847f-c977-48f2-9b70-ad2c8953b44d\smart_classroom_diagram_1778717304404.png)

---

## 🚀 Key Features

1. **Automated Attendance:** The system constantly watches the classroom via a camera stream. Using advanced AI models (like YOLOv8), it detects faces, recognizes enrolled students, and automatically logs their attendance for the day.
2. **Smart Energy Management:** The classroom is divided into distinct **Zones** (A, B, C, and D). By tracking where people are sitting, the system can automatically turn on appliances (like AC, fans, and lights) in occupied zones, and turn them off in empty zones to save energy.
3. **Real-Time Dashboard:** A web dashboard (powered by WebSockets) provides a live view of the classroom, showing where students are seated, who has been marked present, and how much energy and CO2 is being saved today.

---

## 🏗️ How It Works (Architecture)

The following diagram illustrates how the different parts of the system talk to each other.

```mermaid
flowchart TD
    Camera[Camera Stream] -->|Video Frames| Engine[Real-time AI Engine]
    
    subgraph Backend [Python Backend]
        Engine -->|Detects Faces| FaceSvc[Face Recognition Service]
        Engine -->|Detects Positions| ZoneSvc[Zone Management Service]
        FaceSvc --> DB[(SQLite Database)]
        ZoneSvc --> DB
        
        DB -.-> API[REST API & WebSockets]
    end
    
    API -->|Live Updates & Streaming| Frontend[Web Dashboard]
    API -->|Appliance Commands| Hardware[Smart Plugs / Relays]
```

---

## 🔄 The Main Workflows

### 1. Automated Attendance Flow
When a student enters the classroom, the system performs a sequence of actions:

```mermaid
sequenceDiagram
    participant Camera
    participant AI Engine
    participant Database
    
    Camera->>AI Engine: Sends video frame
    AI Engine->>AI Engine: Finds faces (YOLOv8)
    AI Engine->>AI Engine: Matches face with known student
    AI Engine->>Database: Upserts Attendance Log (Marked Present)
    AI Engine-->>Dashboard: Sends Live WebSocket Update
```

### 2. Smart Appliance Control (Zone Management)
To save energy, the system constantly evaluates classroom zones.

```mermaid
stateDiagram-v2
    [*] --> CheckZones: Every Frame
    
    CheckZones --> ZoneEmpty: No students in Zone A
    CheckZones --> ZoneOccupied: Students detected in Zone B
    
    ZoneEmpty --> TurnOff: Send signal to turn off AC/Lights
    TurnOff --> CheckZones
    
    ZoneOccupied --> TurnOn: Send signal to turn on AC/Lights
    TurnOn --> CheckZones
```

## 🛠️ Tech Stack Used

- **Python (aiohttp & asyncio):** Powers the backend server to handle thousands of events per second asynchronously without locking up.
- **YOLOv8 / OpenCV:** Used in the `RealtimeEngine` to detect and process faces in real-time.
- **SQLite:** A lightweight, built-in database used to store student data, facial embeddings, and daily attendance records.
- **WebSockets:** To push real-time camera streams and data updates instantly to the web dashboard.
