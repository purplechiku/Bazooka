import React from 'react';
import { X } from 'lucide-react';

function SettingsModal({ isOpen, onClose, settings, onUpdateSettings }) {
  if (!isOpen) return null;

  return (
    <div className="settings-overlay" onClick={onClose}>
      <div className="settings-modal" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '20px' }}>
          <h3 style={{ fontSize: '20px', fontWeight: '700' }}>Analysis settings</h3>
          <button
            onClick={onClose}
            style={{ background: 'transparent', border: 'none', color: 'var(--muted)', cursor: 'pointer' }}
            aria-label="Close"
          >
            <X size={20} />
          </button>
        </div>

        {/* 3-Class Mode Toggle */}
        <div style={{ border: '1px solid var(--line)', padding: '16px', borderRadius: '4px', marginBottom: '18px', background: 'var(--surface-solid)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <div>
              <div style={{ fontWeight: '700', fontSize: '15px' }}>3-Class mode (Positive / Neutral / Negative)</div>
              <div style={{ fontSize: '13px', color: 'var(--muted)', marginTop: '2px' }}>
                Classifies borderline or ambiguous feedback as neutral.
              </div>
            </div>
            <input
              type="checkbox"
              checked={settings.threeClass}
              onChange={(e) => onUpdateSettings({ ...settings, threeClass: e.target.checked })}
              style={{ width: '18px', height: '18px', accentColor: 'var(--ink)', cursor: 'pointer' }}
            />
          </div>
        </div>

        {/* Neutral Sensitivity Slider */}
        {settings.threeClass && (
          <div style={{ border: '1px solid var(--line)', padding: '16px', borderRadius: '4px', marginBottom: '20px', background: 'var(--surface-solid)' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '10px' }}>
              <span style={{ fontWeight: '700', fontSize: '15px' }}>Neutral boundary sensitivity</span>
              <span style={{ fontFamily: 'var(--font-mono)', fontWeight: '700', color: 'var(--ink)' }}>
                {settings.neutralThreshold.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min="0.51"
              max="0.60"
              step="0.01"
              value={settings.neutralThreshold}
              onChange={(e) => onUpdateSettings({ ...settings, neutralThreshold: parseFloat(e.target.value) })}
            />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '12px', color: 'var(--muted)', marginTop: '6px' }}>
              <span>0.51 (Narrow)</span>
              <span>Default (0.54)</span>
              <span>0.60 (Broad)</span>
            </div>
          </div>
        )}

        <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px' }}>
          <button className="btn ghost sm" onClick={onClose}>
            Cancel
          </button>
          <button className="btn sm" onClick={onClose}>
            Apply changes
          </button>
        </div>
      </div>
    </div>
  );
}

export default SettingsModal;
