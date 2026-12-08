import React, { useState, useEffect, useRef } from 'react';

export function LiveModuleFrame({ moduleDef, environment, onSwitchToCloud }) {
  const [loading, setLoading] = useState(true);
  const [isOffline, setIsOffline] = useState(false);
  const [reloadKey, setReloadKey] = useState(0);
  const iframeRef = useRef(null);

  const targetPort = environment === 'server' ? moduleDef.defaultPort.server : moduleDef.defaultPort.local;
  const targetHost = environment === 'server' ? '124.123.89.162' : '127.0.0.1';
  const targetPath = moduleDef.path || '';
  const targetUrl = `http://${targetHost}:${targetPort}${targetPath}`;

  // Reset loading and error states when module, environment, or reloadKey changes
  useEffect(() => {
    setLoading(true);
    setIsOffline(false);

    // Auto-dismiss the progress bar after 2 seconds even if onLoad didn't bubble
    const progressTimer = setTimeout(() => {
      setLoading(false);
    }, 2200);

    // If local dev environment, verify if port is responding
    let active = true;
    if (environment === 'local') {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 2000);

      fetch(targetUrl, { mode: 'no-cors', signal: controller.signal })
        .then(() => {
          if (active) setIsOffline(false);
        })
        .catch(() => {
          if (active) {
            setIsOffline(true);
            setLoading(false);
          }
        })
        .finally(() => clearTimeout(timeoutId));

      return () => {
        active = false;
        clearTimeout(progressTimer);
        controller.abort();
      };
    }

    return () => clearTimeout(progressTimer);
  }, [moduleDef.id, environment, reloadKey, targetUrl]);

  const handleFrameLoad = () => {
    setLoading(false);
    setIsOffline(false);
  };

  const handleReload = () => {
    setReloadKey(k => k + 1);
  };

  return (
    <div className="module-frame-container">
      {/* Sleek Top Slim Loading Bar (Non-blocking, matches GitHub/YouTube) */}
      {loading && !isOffline && (
        <div className="portal-progress-bar">
          <div className="portal-progress-indicator"></div>
        </div>
      )}

      {/* Offline State Helper (Specifically for Local dev when port is not started yet) */}
      {isOffline && environment === 'local' && (
        <div className="module-offline-card">
          <div className="offline-icon">{moduleDef.icon}</div>
          <h3>Local Engine Offline</h3>
          <p>
            The local service for <b>{moduleDef.title}</b> is not currently responding at{' '}
            <code>http://127.0.0.1:{targetPort}</code>.
          </p>

          <div className="offline-actions">
            <button className="btn-switch-cloud" onClick={onSwitchToCloud}>
              ☁️ Switch to Live Cloud Server (Port {moduleDef.defaultPort.server})
            </button>
            <button className="btn-retry" onClick={handleReload}>
              🔄 Retry Connection
            </button>
          </div>

          <div className="offline-hint">
            <span>To start this service locally, run:</span>
            <code>
              {moduleDef.id === 'vehicle' && 'python d:\\godezk_device_ops_v1\\medanta-hospital-vehicle-tracker\\backend\\vehicle_tracker.py'}
              {moduleDef.id === 'face' && 'python d:\\godezk_device_ops_v1\\medanta-hospital-face-tracker\\backend\\face_tracker.py'}
              {moduleDef.id === 'ppe' && 'python d:\\godezk_device_ops_v1\\medanta-hospital-icu-ppe-tracker\\backend\\server.py'}
              {moduleDef.id === 'handwash' && 'python d:\\godezk_device_ops_v1\\medanta-hospital-handwash-monitor\\backend\\server.py'}
              {moduleDef.id === 'counter' && 'python d:\\godezk_device_ops_v1\\medanta-hospital-counter-monitor\\backend\\server.py'}
            </code>
          </div>
        </div>
      )}

      {/* The Live Auto-Synced Iframe (Always active & interactive) */}
      {!isOffline && (
        <iframe
          ref={iframeRef}
          key={`${moduleDef.id}-${environment}-${reloadKey}`}
          src={targetUrl}
          className="module-iframe"
          title={moduleDef.title}
          onLoad={handleFrameLoad}
          allow="camera; microphone; display-capture; autoplay; encrypted-media; fullscreen"
        />
      )}
    </div>
  );
}
