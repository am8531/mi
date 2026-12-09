import { useState } from 'react';
import { CheckCircle2, Download, Smartphone, Wifi, WifiOff } from 'lucide-react';
import { usePWAInstall } from '../hooks/usePWAInstall';

/**
 * In-Settings Offline-First PWA Install Card:
 * Lets users install Mi as a standalone offline app via native beforeinstallprompt,
 * provides guided iOS Safari Add-to-Home-Screen instructions, and shows offline readiness.
 */
export function PWAInstallSection() {
  const { isInstallable, isInstalled, isIOS, isOnline, offlineReady, install } =
    usePWAInstall();
  const [showGuide, setShowGuide] = useState(false);
  const [installMessage, setInstallMessage] = useState<string | null>(null);

  const handleInstallClick = async () => {
    setInstallMessage(null);
    if (isInstallable) {
      const outcome = await install();
      if (outcome === 'accepted') {
        setInstallMessage('Mi is now installed for offline use.');
      } else if (outcome === 'dismissed') {
        setInstallMessage('Install dismissed — you can install anytime from here.');
      }
      return;
    }
    setShowGuide((prev) => !prev);
  };

  return (
    <section
      data-testid="pwa-install-section"
      className="p-3.5 rounded-xl bg-white border border-[#242329]/22 space-y-3"
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="text-sm font-medium text-[#242329]">
            Offline App (PWA)
          </div>
          <p className="font-sketch-mono text-[11px] text-[#6c6a74] mt-0.5 leading-relaxed">
            Mi’s 3D paper world, touch reflexes, circadian clock &amp; neural brain run completely offline. Cloud Gemini chat reconnects when online.
          </p>
        </div>
        <div className="flex items-center gap-1 shrink-0 font-sketch-mono text-[10px] text-[#6c6a74]">
          {isOnline ? (
            <>
              <Wifi className="w-3.5 h-3.5 text-[#3e644a]" />
              <span>online</span>
            </>
          ) : (
            <>
              <WifiOff className="w-3.5 h-3.5 text-[#8a4d2c]" />
              <span>offline</span>
            </>
          )}
        </div>
      </div>

      {isInstalled ? (
        <div
          data-testid="pwa-installed-status"
          className="flex items-center gap-2 px-3 py-2 rounded-lg bg-[#edf3ee] border border-[#3e644a]/30 text-xs font-sketch-mono text-[#2e4d38]"
        >
          <CheckCircle2 className="w-4 h-4 shrink-0" />
          <span>Installed · Ready Offline</span>
        </div>
      ) : (
        <button
          type="button"
          data-testid="pwa-install-btn"
          onClick={handleInstallClick}
          className="w-full py-2.5 px-3 rounded-xl ink-btn-active text-xs font-medium flex items-center justify-center gap-2 cursor-pointer"
        >
          {isIOS ? (
            <Smartphone className="w-4 h-4 shrink-0" />
          ) : (
            <Download className="w-4 h-4 shrink-0" />
          )}
          <span>
            {isIOS
              ? 'Install Mi on iPhone / iPad'
              : 'Install Mi App (Offline)'}
          </span>
        </button>
      )}

      {offlineReady && !isInstalled && (
        <p className="font-sketch-mono text-[10px] text-[#3e644a]">
          offline bundle cached — Mi’s world &amp; neural brain will open even without internet.
        </p>
      )}

      {installMessage && (
        <p className="font-sketch-mono text-[10px] text-[#313466]">
          {installMessage}
        </p>
      )}

      {showGuide && !isInstalled && (
        <div
          data-testid="pwa-install-guide"
          className="p-2.5 rounded-lg bg-[#f8f7f3] border border-[#242329]/25 font-sketch-mono text-[11px] text-[#242329] space-y-1.5 leading-relaxed"
        >
          {isIOS ? (
            <>
              <div className="font-semibold">Install on iOS Safari:</div>
              <ol className="list-decimal list-inside space-y-1 text-[10px] text-[#4e4c56]">
                <li>Tap the Share icon in Safari’s bottom toolbar.</li>
                <li>Scroll down and tap “Add to Home Screen”.</li>
                <li>Open Mi from your home screen for fullscreen offline play.</li>
              </ol>
            </>
          ) : (
            <>
              <div className="font-semibold">Install from your browser:</div>
              <p className="text-[10px] text-[#4e4c56]">
                Open Mi in its own top-level Chrome/Edge tab, then click the install icon in the address bar (or Menu → Install App) to save Mi for offline play.
              </p>
            </>
          )}
        </div>
      )}
    </section>
  );
}
