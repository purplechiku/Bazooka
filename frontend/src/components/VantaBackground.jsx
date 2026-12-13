import { useEffect, useRef } from 'react';

/**
 * Interactive 3D Vanta Birds background component.
 * Uses Three.js & Vanta.js loaded via CDN in index.html.
 */
function VantaBackground() {
  const vantaRef = useRef(null);
  const effectRef = useRef(null);

  useEffect(() => {
    let checkInterval = null;

    const initVanta = () => {
      if (typeof window !== 'undefined' && window.VANTA && window.VANTA.BIRDS && vantaRef.current) {
        try {
          if (effectRef.current) {
            effectRef.current.destroy();
          }
          effectRef.current = window.VANTA.BIRDS({
            el: vantaRef.current,
            mouseControls: true,
            touchControls: true,
            gyroControls: false,
            minHeight: 200.00,
            minWidth: 200.00,
            scale: 1.00,
            scaleMobile: 1.00,
            backgroundColor: 0xfffad3,
            color1: 0xe03f63,
            color2: 0x2fcac8,
            backgroundAlpha: 0.72,
          });
          return true;
        } catch (err) {
          console.error("Vanta Birds initialization error:", err);
        }
      }
      return false;
    };

    if (!initVanta()) {
      checkInterval = setInterval(() => {
        if (initVanta()) {
          clearInterval(checkInterval);
        }
      }, 100);
    }

    return () => {
      if (checkInterval) clearInterval(checkInterval);
      if (effectRef.current) {
        try {
          effectRef.current.destroy();
        } catch (e) {
          // ignore cleanup errors
        }
      }
    };
  }, []);

  return (
    <div
      id="vanta-bg"
      ref={vantaRef}
      style={{
        position: 'fixed',
        top: 0,
        left: 0,
        width: '100vw',
        height: '100vh',
        zIndex: 0,
        pointerEvents: 'auto',
        overflow: 'hidden'
      }}
    />
  );
}

export default VantaBackground;
