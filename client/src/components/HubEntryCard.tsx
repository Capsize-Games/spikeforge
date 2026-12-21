import type { HubEntryCard as Entry } from "../hubTypes";

interface Props {
  entry: Entry;
  selected: boolean;
  loadable: boolean;
  readOnly: boolean;
  onSelect: (id: string) => void;
  onLoad: (id: string) => void;
  onDownload: (id: string) => void;
  onInspect: (id: string) => void;
  onImport: (id: string) => void;
}

function sizeLabel(bytes: number | null): string {
  if (bytes === null) return "size unknown";
  return `${(bytes / 1024 ** 2).toFixed(1)} MB`;
}

/** One hub catalog entry with its availability and actions. */
export function HubEntryCard({
  entry,
  selected,
  loadable,
  readOnly,
  onSelect,
  onLoad,
  onDownload,
  onInspect,
  onImport,
}: Props) {
  const canInspect =
    !readOnly || entry.source === "reference" || entry.source === "bundled";
  const badgeOk = loadable || entry.available;
  const badgeText = loadable
    ? "ready to test"
    : entry.available
      ? "available"
      : (entry.reason ?? "unavailable");

  return (
    <li className={`hub-card${selected ? " selected" : ""}`}>
      <button
        type="button"
        className="hub-card-main"
        onClick={() => onSelect(entry.id)}
        aria-pressed={selected}
      >
        <span className="hub-name">
          {entry.name}
          {entry.cached && <span className="hub-cached">cached</span>}
        </span>
        <span className={`hub-badge ${badgeOk ? "ok" : "off"}`}>
          {badgeText}
        </span>
        <span className="hub-meta">
          {entry.framework} · {entry.kind} ·{" "}
          {sizeLabel(entry.size_bytes)} · {entry.license}
        </span>
      </button>
      {(selected || loadable) && (
        <div className="hub-actions">
          {loadable && (
            <button
              type="button"
              className="hub-btn-primary"
              data-testid="hub-load"
              onClick={() => onLoad(entry.id)}
            >
              load &amp; test
            </button>
          )}
          {selected && !readOnly && (
            <button type="button" onClick={() => onDownload(entry.id)}>
              download
            </button>
          )}
          {selected && canInspect && (
            <button type="button" onClick={() => onInspect(entry.id)}>
              inspect
            </button>
          )}
          {selected && !readOnly && (
            <button type="button" onClick={() => onImport(entry.id)}>
              import
            </button>
          )}
        </div>
      )}
    </li>
  );
}
