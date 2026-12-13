import React, { useState, useEffect } from 'react';
import VantaBackground from './components/VantaBackground.jsx';
import Header from './components/Header.jsx';
import SettingsModal from './components/SettingsModal.jsx';
import TabSingleSentence from './components/TabSingleSentence.jsx';
import TabAspect from './components/TabAspect.jsx';
import TabStreams from './components/TabStreams.jsx';
import TabBatch from './components/TabBatch.jsx';
import { checkHealth } from './api';

const TABS = [
  { id: 'single', label: 'Analyser' },
  { id: 'aspect', label: 'Aspect breakdown' },
  { id: 'streams', label: 'Live streams' },
  { id: 'batch', label: 'Batch upload' },
];

function App() {
  const [activeTab, setActiveTab] = useState('single');
  const [isSettingsOpen, setIsSettingsOpen] = useState(false);
  const [isOnline, setIsOnline] = useState(false);

  const [settings, setSettings] = useState({
    threeClass: true,
    neutralThreshold: 0.54,
  });

  useEffect(() => {
    const pingBackend = async () => {
      const res = await checkHealth();
      if (res && res.status === 'healthy') {
        setIsOnline(true);
      } else {
        setIsOnline(false);
      }
    };

    pingBackend();
    const interval = setInterval(pingBackend, 8000);
    return () => clearInterval(interval);
  }, []);

  return (
    <>
      {/* 1. Interactive 3D Vanta Birds Background Canvas */}
      <VantaBackground />

      {/* 2. Main Foreground Container */}
      <div className="app-container" id="top">
        {/* Header with Centered Website Name */}
        <Header
          isOnline={isOnline}
          onOpenSettings={() => setIsSettingsOpen(true)}
        />

        {/* Minimalist Tab Navigation Bar */}
        <div className="nav-bar">
          <div className="wrap">
            <nav className="nav-tabs" aria-label="Main navigation">
              {TABS.map((tab) => {
                const isActive = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    id={`nav-${tab.id}`}
                    type="button"
                    className={`nav-tab-btn ${isActive ? 'active' : ''}`}
                    onClick={() => setActiveTab(tab.id)}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </nav>
          </div>
        </div>

        {/* Main View Area */}
        <main className="wrap" style={{ flex: 1, paddingBottom: '48px' }}>
          {activeTab === 'single' && <TabSingleSentence settings={settings} />}
          {activeTab === 'aspect' && <TabAspect settings={settings} />}
          {activeTab === 'streams' && <TabStreams settings={settings} />}
          {activeTab === 'batch' && <TabBatch settings={settings} />}
        </main>

        {/* Minimalist Footer */}
        <footer>
          <div className="wrap">
            <span>© 2026 Bazooka – Classical ML Sentiment Analyser</span>
            <ul>
              <li><span style={{ color: 'var(--muted)' }}>50,000 TF-IDF features</span></li>
              <li><span style={{ color: 'var(--muted)' }}>Linear SVM</span></li>
              <li><span style={{ color: 'var(--muted)' }}>Sub-millisecond inference</span></li>
            </ul>
          </div>
        </footer>
      </div>

      {/* Settings Modal */}
      <SettingsModal
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        settings={settings}
        onUpdateSettings={setSettings}
      />
    </>
  );
}

export default App;
