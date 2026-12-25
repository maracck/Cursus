import {
  Activity,
  BarChart3,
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
}

export function TopBar({
  activeTab,
  onSelectTab,
  system,
  connection,
  paused,
  bufferedCount,
  onTogglePause,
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
            onClick={() => onSelectTab('live')}
          >
            <Radio size={13} aria-hidden="true" />
            <span>Live</span>
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'calls' ? 'active' : ''}`}
            onClick={() => onSelectTab('calls')}
          >
            <History size={13} aria-hidden="true" />
            <span>Calls</span>
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === 'benchmarks' ? 'active' : ''}`}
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
