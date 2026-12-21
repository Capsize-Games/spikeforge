import { useState } from "react";

import { LEARN_TOPICS } from "../data/learnTopics";

interface Props {
  onOpenHub: () => void;
  onOpenTours: () => void;
}

/** Plain-English learning section covering SNN basics, models, and usage. */
export function LearnPanel({ onOpenHub, onOpenTours }: Props) {
  const [topicId, setTopicId] = useState(LEARN_TOPICS[0].id);
  const topic =
    LEARN_TOPICS.find((item) => item.id === topicId) ?? LEARN_TOPICS[0];

  return (
    <div className="learn-layout" data-testid="learn-panel">
      <nav className="learn-nav" aria-label="Learn topics">
        {LEARN_TOPICS.map((item) => {
          const active = item.id === topic.id;
          return (
            <button
              key={item.id}
              type="button"
              className={`learn-nav-item${active ? " active" : ""}`}
              aria-current={active ? "page" : undefined}
              onClick={() => setTopicId(item.id)}
            >
              <span className="learn-nav-title">{item.title}</span>
              <span className="learn-nav-summary">{item.summary}</span>
            </button>
          );
        })}

        <div className="learn-nav-actions">
          <button type="button" className="apply small" onClick={onOpenHub}>
            Open Hub
          </button>
          <button
            type="button"
            className="learn-link-btn"
            onClick={onOpenTours}
          >
            Guided tours
          </button>
        </div>
      </nav>

      <article className="learn-body">
        <header className="learn-head">
          <h2>{topic.title}</h2>
          <p>{topic.summary}</p>
        </header>

        <div className="learn-grid">
          {topic.items.map((item) => (
            <section key={item.title} className="learn-card">
              <div className="learn-card-head">
                <h3>{item.title}</h3>
                {item.badge && (
                  <span
                    className={`hub-badge ${
                      item.badge === "ready to test" ? "ok" : "off"
                    }`}
                  >
                    {item.badge}
                  </span>
                )}
              </div>
              <p>{item.body}</p>
              {item.example && (
                <p className="learn-example">{item.example}</p>
              )}
            </section>
          ))}
        </div>

        {topic.code && (
          <pre className="learn-code">
            <code>{topic.code}</code>
          </pre>
        )}

        {topic.links && (
          <div className="learn-links">
            {topic.links.map((link) => (
              <a
                key={link.href}
                href={link.href}
                target="_blank"
                rel="noopener noreferrer"
                className="learn-link-btn"
              >
                {link.label} ↗
              </a>
            ))}
          </div>
        )}
      </article>
    </div>
  );
}
