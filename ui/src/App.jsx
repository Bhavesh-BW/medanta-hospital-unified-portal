import React, { useState, useEffect, useRef } from 'react';
import { MODULE_REGISTRY } from './modules/registry';
import { LiveModuleFrame } from './modules/LiveModuleFrame';
import './sidebar.css';

export function App() {
  const [activeModuleId, setActiveModuleId] = useState(() => {
    try {
      const params = new URLSearchParams(window.location.search);
      const tabParam = params.get('tab');
      if (tabParam && MODULE_REGISTRY.some(m => m.id === tabParam)) return tabParam;
      const hash = window.location.hash.replace('#', '');
      if (hash && MODULE_REGISTRY.some(m => m.id === hash)) return hash;
      const saved = localStorage.getItem('portal_active_tab');
      if (saved && MODULE_REGISTRY.some(m => m.id === saved)) return saved;
    } catch (e) {}
    return 'ppe';
  });

  const [environment, setEnvironment] = useState(() => {
    try {
      const params = new URLSearchParams(window.location.search);
      const envParam = params.get('env');
      if (envParam === 'local' || envParam === 'server') return envParam;
      const saved = localStorage.getItem('portal_env');
      if (saved === 'local' || saved === 'server') return saved;
    } catch (e) {}
    return 'server'; // Default to Cloud Server (all 5 live RTX GPU services)
  });

  // Docked/pinned sidebar state for wide screens
  const [isPinned, setIsPinned] = useState(() => {
    try {
      const params = new URLSearchParams(window.location.search);
      if (params.get('pinned') === 'true') return true;
      return localStorage.getItem('portal_sidebar_pinned') === 'true';
    } catch (e) {
      return false;
    }
  });

  // Drawer sidebar open/close state (used when not pinned)
  const [isSidebarOpen, setIsSidebarOpen] = useState(() => {
    try {
      const params = new URLSearchParams(window.location.search);
      return params.get('sidebar') === 'open';
    } catch (e) {
      return false;
    }
  });
  const closeTimerRef = useRef(null);

  // Reload trigger counter to force reload iframe on demand
  const [reloadCounter, setReloadCounter] = useState(0);

  const handleMouseEnterHamburger = () => {
    if (isPinned) return;
    if (closeTimerRef.current) clearTimeout(closeTimerRef.current);
    setIsSidebarOpen(true);
  };

  const handleMouseEnterSidebar = () => {
    if (isPinned) return;
    if (closeTimerRef.current) clearTimeout(closeTimerRef.current);
  };

  const handleMouseLeaveSidebar = () => {
    if (isPinned) return;
    if (closeTimerRef.current) clearTimeout(closeTimerRef.current);
    closeTimerRef.current = setTimeout(() => {
      setIsSidebarOpen(false);
    }, 280);
  };

  const handleSelectPage = (id) => {
    setActiveModuleId(id);
    if (!isPinned) {
      setIsSidebarOpen(false);
    }
    try {
      localStorage.setItem('portal_active_tab', id);
      window.location.hash = id;
    } catch (e) {}
  };

  const handleEnvChange = (env) => {
    setEnvironment(env);
    try {
      localStorage.setItem('portal_env', env);
    } catch (e) {}
  };

  const handleTogglePin = () => {
    setIsPinned(prev => {
      const next = !prev;
      try {
        localStorage.setItem('portal_sidebar_pinned', String(next));
      } catch (e) {}
      if (next) setIsSidebarOpen(true);
      return next;
    });
  };

  const handleReloadFrame = () => {
    setReloadCounter(c => c + 1);
  };

  const [currentTime, setCurrentTime] = useState('');

  // Live IST Clock
  useEffect(() => {
    const updateClock = () => {
      const now = new Date();
      const utc = now.getTime() + (now.getTimezoneOffset() * 60000);
      const istDate = new Date(utc + (3600000 * 5.5));
      setCurrentTime(istDate.toLocaleTimeString('en-US', {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: true
      }) + ' IST');
    };
    updateClock();
    const interval = setInterval(updateClock, 1000);
    return () => clearInterval(interval);
  }, []);

  // Close unpinned sidebar on Escape key
  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape' && isSidebarOpen && !isPinned) {
        setIsSidebarOpen(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isSidebarOpen, isPinned]);

  // Find active module metadata
  const activeModule = MODULE_REGISTRY.find(m => m.id === activeModuleId) || MODULE_REGISTRY[0];

  // Resolve Standalone Module URL
  const targetPort = environment === 'server' ? activeModule.defaultPort.server : activeModule.defaultPort.local;
  const targetHost = environment === 'server' ? '124.123.89.162' : '127.0.0.1';
  const targetPath = activeModule.path || '';
  const standaloneUrl = `http://${targetHost}:${targetPort}${targetPath}`;

  return (
    <div className={`portal-shell ${isPinned ? 'sidebar-pinned' : ''}`}>
      {/* ── Top App Bar (Slim, Always Accessible) ────────────────────── */}
      <header className="portal-topbar">
        <div className="topbar-left">
          {/* 3-Line Hamburger Menu Button (hidden if pinned) */}
          {!isPinned && (
            <button
              className="hamburger-btn"
              onClick={() => setIsSidebarOpen(prev => !prev)}
              onMouseEnter={handleMouseEnterHamburger}
              title="Navigation Menu (Click or Hover to open)"
              aria-label="Navigation Menu"
            >
              <span className="hamburger-line"></span>
              <span className="hamburger-line"></span>
              <span className="hamburger-line"></span>
            </button>
          )}

          {/* Brand */}
          <div className="topbar-brand">
            <div className="topbar-brand-icon">
              <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
                <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                <path d="M9 12l2 2 4-4" />
              </svg>
            </div>
            <div className="topbar-brand-text">
              <span className="topbar-title">Medanta Operations</span>
              <span className="topbar-subtitle">Hospital AI Suite · 6 Vision Engines</span>
            </div>
          </div>

          <div className="topbar-divider"></div>

          {/* Active Module Indicator */}
          <div className="active-module-pill">
            <span className="active-module-icon">{activeModule.icon}</span>
            <span className="active-module-name">{activeModule.title}</span>
            <span className="active-module-status">● LIVE</span>
          </div>

          {/* Quick Pop Out Action (Opens Standalone Project) */}
          <a
            href={standaloneUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="topbar-action-btn"
            title={`Open ${activeModule.title} standalone in a new tab (${targetHost}:${targetPort})`}
          >
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
              <path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"></path>
              <polyline points="15 3 21 3 21 9"></polyline>
              <line x1="10" y1="14" x2="21" y2="3"></line>
            </svg>
            <span>Pop Out</span>
          </a>

          {/* Quick Sync / Reload Action */}
          <button
            onClick={handleReloadFrame}
            className="topbar-action-btn"
            title="Reload and auto-sync this module"
          >
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
              <polyline points="23 4 23 10 17 10"></polyline>
              <polyline points="1 20 1 14 7 14"></polyline>
              <path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"></path>
            </svg>
            <span>Sync</span>
          </button>
        </div>

        <div className="topbar-right">
          {/* Host Environment Switcher (Cloud Server vs Local Dev) */}
          <div className="topbar-env-switch">
            <span className="topbar-env-label">Host:</span>
            <div className="topbar-env-pills">
              <button
                className={`topbar-env-btn ${environment === 'server' ? 'active' : ''}`}
                onClick={() => handleEnvChange('server')}
                title="Connect to Cloud Server (Port 310xx, RTX GPU)"
              >
                ☁️ Cloud Server
              </button>
              <button
                className={`topbar-env-btn ${environment === 'local' ? 'active' : ''}`}
                onClick={() => handleEnvChange('local')}
                title="Connect to Local Machine (Port 81xx)"
              >
                💻 Local Dev
              </button>
            </div>
          </div>

          {/* Live IST Clock */}
          <div className="topbar-clock">
            <span className="clock-dot"></span>
            <span>{currentTime || 'Loading...'}</span>
          </div>
        </div>
      </header>

      {/* ── Backdrop for Drawer Mode (Click to Close) ────────────────── */}
      {isSidebarOpen && !isPinned && (
        <div
          className="sidebar-backdrop"
          onClick={() => setIsSidebarOpen(false)}
          title="Click to close menu"
        />
      )}

      {/* ── Slide-Out / Pinned Navigation Sidebar ───────────────────── */}
      <aside
        className={`portal-sidebar ${isSidebarOpen || isPinned ? 'open' : ''}`}
        onMouseEnter={handleMouseEnterSidebar}
        onMouseLeave={handleMouseLeaveSidebar}
      >
        {/* Brand Header with Pin and Close Controls */}
        <div className="sidebar-brand">
          <div className="brand-emblem">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
              <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
              <path d="M9 12l2 2 4-4" />
            </svg>
          </div>
          <div className="brand-info">
            <h2>Medanta Operations</h2>
            <p>Hospital Vision AI Suite</p>
          </div>

          {/* Pin Sidebar Toggle Button */}
          <button
            className={`sidebar-pin-btn ${isPinned ? 'active' : ''}`}
            onClick={handleTogglePin}
            title={isPinned ? 'Unpin sidebar (auto-hide drawer mode)' : 'Pin sidebar (keep docked)'}
          >
            📌
          </button>

          {/* Close Button (for Drawer mode) */}
          {!isPinned && (
            <button
              className="sidebar-close-btn"
              onClick={() => setIsSidebarOpen(false)}
              title="Close menu"
            >
              ✕
            </button>
          )}
        </div>

        {/* Navigation Modules (All 6 Vision Engines) */}
        <nav className="sidebar-nav">
          <div className="nav-section-title">Clinical &amp; Operations AI (6 Engines)</div>
          {MODULE_REGISTRY.map((mod) => {
            const isActive = mod.id === activeModuleId;
            return (
              <button
                key={mod.id}
                className={`nav-item ${isActive ? 'active' : ''}`}
                onClick={() => handleSelectPage(mod.id)}
                title={`Open ${mod.title}`}
              >
                <span className="nav-icon">{mod.icon}</span>
                <div className="nav-label">
                  <div className="nav-title">
                    <span>{mod.title}</span>
                  </div>
                  <span className="nav-sub">{mod.subtitle}</span>
                </div>
                {mod.badge && (
                  <span className={`nav-badge ${mod.badgeType}`}>
                    {mod.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Footer / Telemetry */}
        <div className="sidebar-footer">
          <div className="system-status">
            <span>
              <span className="status-dot" style={{ marginRight: 6 }}></span>
              {environment === 'server' ? 'Cloud Server (RTX GPU)' : 'Local Machine (Dev Mode)'}
            </span>
            <span style={{ fontFamily: 'JetBrains Mono, monospace', fontSize: 10, color: '#64748b' }}>
              {environment === 'server' ? 'Port 310xx' : 'Port 81xx'}
            </span>
          </div>
        </div>
      </aside>

      {/* ── Active Module Viewport (Auto-Synced Live Engine) ─────────── */}
      <main className="portal-viewport">
        <LiveModuleFrame
          key={`${activeModule.id}-${environment}-${reloadCounter}`}
          moduleDef={activeModule}
          environment={environment}
          onSwitchToCloud={() => handleEnvChange('server')}
        />
      </main>
    </div>
  );
}
