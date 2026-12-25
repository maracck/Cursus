import {
  Activity,
  AlertTriangle,
  BarChart3,
  Bell,
  BellOff,
  CheckCircle2,
  History,
  Pause,
  Play,
  Radio,
  WifiOff,
  XCircle,
} from 'lucide-react';
import type { NavTab, StreamConnectionState, SystemStatus } from '../types';

interface TopBarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  system: SystemStatus;
  connection: StreamConnectionState;
  paused: boolean;
  bufferedCount: number;
  onTogglePause: () => void;
  alertsEnabled: boolean;
  activeAlertCount: number;
  onOpenAlertSettings: () => void;
}

export function TopBar({
  activeTab,
  onSelectTab,
  system,
  connection,
  paused,
  bufferedCount,
  onTogglePause,
  alertsEnabled,
  activeAlertCount,
  onOpenAlertSettings,
}: TopBarProps) {
  return (
    <header className="topbar">
      <div className="topbar-left">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            <Activity size={14} />
          </span>
          <span>AGENT MONITOR</span>
        </div>

        <nav className="nav-tabs" aria-label="Dashboard sections">
          <button
            type="button"
            className={`nav-tab ${activeTab === 'live' ? 'active' : ''}`}
            aria-current={activeTab === 'live' ? 'page' : undefined}
            onClick={() => onSelectTab('live')}
          >
            <Radio size={13} aria-hidden="true" />
            <span>Live</span>
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'calls' ? 'active' : ''}`}
            aria-current={activeTab === 'calls' ? 'page' : undefined}
            onClick={() => onSelectTab('calls')}
          >
            <History size={13} aria-hidden="true" />
            <span>Calls</span>
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'benchmarks' ? 'active' : ''}`}
            aria-current={activeTab === 'benchmarks' ? 'page' : undefined}
            onClick={() => onSelectTab('benchmarks')}
          >
            <BarChart3 size={13} aria-hidden="true" />
            <span>Benchmarks</span>
          </button>
        </nav>
      </div>

      <div className="topbar-right">
        <span
          className={`status-pill ${system.ollama_online ? 'ok' : 'err'}`}
          title={
            system.ollama_online && system.ollama_version
              ? `Ollama v${system.ollama_version}`
              : 'Ollama endpoint status'
          }
        >
          {system.ollama_online ? (
            <CheckCircle2 size={12} aria-hidden="true" />
          ) : (
            <XCircle size={12} aria-hidden="true" />
          )}
          <span>ollama: {system.ollama_online ? 'online' : 'offline'}</span>
        </span>

        <span
          className={`status-pill ${
            connection === 'live' ? 'cyan' : connection === 'reconnecting' ? 'warn' : ''
          }`}
        >
          {connection === 'live' ? (
            <span className="pulse-dot" aria-hidden="true" />
          ) : (
            <WifiOff size={12} aria-hidden="true" />
          )}
          <span>stream: {connection}</span>
        </span>

        <button
          type="button"
          className={`alerts-btn ${
            alertsEnabled && activeAlertCount > 0 ? 'warn' : !alertsEnabled ? 'muted' : ''
          }`}
          onClick={onOpenAlertSettings}
          aria-haspopup="dialog"
        >
          {!alertsEnabled ? (
            <BellOff size={12} aria-hidden="true" />
          ) : activeAlertCount > 0 ? (
            <AlertTriangle size={12} aria-hidden="true" />
          ) : (
            <Bell size={12} aria-hidden="true" />
          )}
          <span>
            {!alertsEnabled
              ? 'Alerts off'
              : activeAlertCount > 0
                ? `Alerts (${activeAlertCount})`
                : 'Alerts'}
          </span>
        </button>

        <button
          type="button"
          className={`pause-btn ${paused ? 'paused' : ''}`}
          onClick={onTogglePause}
          aria-pressed={paused}
        >
          {paused ? <Play size={12} aria-hidden="true" /> : <Pause size={12} aria-hidden="true" />}
          <span>
            {paused
              ? bufferedCount > 0
                ? `Resume feed (+${bufferedCount})`
                : 'Resume feed'
              : 'Pause feed'}
          </span>
        </button>
      </div>
    </header>
  );
}
