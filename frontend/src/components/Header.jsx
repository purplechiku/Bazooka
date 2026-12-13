import React from 'react';
import { Sliders } from 'lucide-react';

function Header({ isOnline, onOpenSettings }) {
  return (
    <header className="site-header">
      <div className="wrap">
        {/* Top Utility Controls */}
        <div className="header-top-bar">
          <div className="header-left">
            <span className="mark" aria-hidden="true">
              <i></i><i></i><i></i>
            </span>
            <div className="status-pill" title={isOnline ? "FastAPI Backend Connected" : "Backend Offline"}>
              <span className={`status-dot ${isOnline ? '' : 'offline'}`} />
              <span>{isOnline ? 'Online' : 'Offline'}</span>
            </div>
          </div>

          <div className="header-right">
            <button
              className="btn ghost sm"
              onClick={onOpenSettings}
              title="Configure sensitivity and classes"
            >
              <Sliders size={14} />
              <span>Settings</span>
            </button>
          </div>
        </div>

        {/* Center of the Page: Prominent Website Name in Large Font */}
        <div className="brand-center-hero">
          <a href="#top" className="brand-main-title">
            Bazooka
          </a>
          <span className="brand-main-sub">Sentiment Analyser</span>
        </div>
      </div>
    </header>
  );
}

export default Header;

