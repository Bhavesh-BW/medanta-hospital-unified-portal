import React, { useState } from 'react';

export function FaceRecognitionModule({ apiBase }) {
  const [faceConfig, setFaceConfig] = useState({
    rtsp_url: 'rtsp://124.123.89.162:31554/live/recep1',
    confidence: 0.65,
    liveness: true,
  });

  return (
    <div className="face-scope module-container">
      {/* ── TOP HEADER (Matching Portal Design) ── */}
      <header className="app-header" style={{
        background: '#ffffff',
        border: '1px solid #e2e8f0',
        borderRadius: 14,
        padding: '16px 24px',
        marginBottom: 20,
        boxShadow: '0 1px 3px rgba(0, 0, 0, 0.04)',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'space-between'
      }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 14 }}>
          <div style={{
            width: 44,
            height: 44,
            borderRadius: 12,
            background: 'linear-gradient(135deg, #6366f1 0%, #4f46e5 100%)',
            display: 'grid',
            placeItems: 'center',
            color: '#fff',
            fontSize: 22,
            boxShadow: '0 4px 14px rgba(99, 102, 241, 0.4)',
            flexShrink: 0
          }}>
            👤
          </div>
          <div>
            <h1 style={{ margin: 0, fontSize: 18, fontWeight: 800, color: '#0f172a', letterSpacing: '-0.3px' }}>
              Harley's Staff Face Recognition & Biometric Access
            </h1>
            <p style={{ margin: '3px 0 0', fontSize: 12, color: '#64748b', fontWeight: 500 }}>
              Plug-and-play module slot &nbsp;|&nbsp; Biometric Attendance &nbsp;|&nbsp; Ready to connect to <code>d:\godezk_device_ops_v1\face_recognition</code>
            </p>
          </div>
        </div>

        <div style={{
          display: 'inline-flex',
          alignItems: 'center',
          gap: 6,
          background: '#eef2ff',
          color: '#4f46e5',
          border: '1px solid #c7d2fe',
          padding: '6px 12px',
          borderRadius: 20,
          fontSize: 11,
          fontWeight: 800,
          textTransform: 'uppercase'
        }}>
          <span>●</span> Modular Extension Ready
        </div>
      </header>

      {/* Info Card */}
      <div style={{
        background: '#ffffff',
        border: '1px solid #e2e8f0',
        borderRadius: 16,
        padding: 28,
        boxShadow: '0 1px 3px rgba(0,0,0,0.05)',
        marginBottom: 24,
      }}>
        <h3 style={{ margin: '0 0 10px', fontSize: 16, fontWeight: 800, color: '#1e293b' }}>
          ✨ Modular Architecture Demonstration
        </h3>
        <p style={{ margin: 0, fontSize: 13, color: '#475569', lineHeight: 1.6 }}>
          This page proves how easily new modules can be plugged into the <strong>Unified Harley's Operations Portal</strong>.
          You can hook your existing Python face recognition pipeline (e.g. from <code>face_recognition</code> or <code>attendance_dashboard_backend</code>) right here:
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 16, marginTop: 20 }}>
          <div style={{ background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 12, padding: 18 }}>
            <b style={{ display: 'block', fontSize: 13, color: '#0f172a', marginBottom: 6 }}>1. Plug Engine</b>
            <span style={{ fontSize: 12, color: '#64748b' }}>
              Run face recognition service on a dedicated port (e.g. <code>8180</code>).
            </span>
          </div>

          <div style={{ background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 12, padding: 18 }}>
            <b style={{ display: 'block', fontSize: 13, color: '#0f172a', marginBottom: 6 }}>2. Live Feed & HUD</b>
            <span style={{ fontSize: 12, color: '#64748b' }}>
              Displays staff bounding boxes, employee ID, confidence score, and anti-spoofing liveness.
            </span>
          </div>

          <div style={{ background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: 12, padding: 18 }}>
            <b style={{ display: 'block', fontSize: 13, color: '#0f172a', marginBottom: 6 }}>3. Attendance Logging</b>
            <span style={{ fontSize: 12, color: '#64748b' }}>
              Synchronizes check-in and check-out times with the bakery attendance records.
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

