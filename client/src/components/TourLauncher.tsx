import { GraduationCap } from "lucide-react";

import { HELP } from "../helpText";
import { useI18n } from "../i18n/I18nProvider";
import type { TourLesson } from "../tour/types";
import { HelpTip } from "./HelpTip";
import { IconButton } from "./IconButton";

interface Props {
  lessons: TourLesson[];
  open: boolean;
  active?: boolean;
  onToggle: () => void;
  onOpen: (id: string) => void;
  onOpenLearn?: () => void;
}

/** "Guided tours" header control and the lesson menu it reveals. */
export function TourLauncher({
  lessons,
  open,
  active = false,
  onToggle,
  onOpen,
  onOpenLearn,
}: Props) {
  const { t } = useI18n();
  const btnClass =
    !open && !active ? "tour-launch-btn pulse" : "tour-launch-btn";
  return (
    <div className="tour-launch-wrap" data-tour="tour-launcher">
      <IconButton
        icon={GraduationCap}
        label={t("tour.title")}
        onClick={onToggle}
        expanded={open}
        className={btnClass}
        menu
      />
      <HelpTip text={HELP.tour} />

      {open && (
        <div className="tour-menu" role="menu">
          <div className="tour-menu-head">{t("tour.intro")}</div>
          {lessons.map((lesson) => (
            <button
              key={lesson.id}
              type="button"
              className="tour-menu-item"
              role="menuitem"
              onClick={() => onOpen(lesson.id)}
            >
              <span className="tour-menu-name">{lesson.name}</span>
              <span className="tour-menu-summary">{lesson.summary}</span>
            </button>
          ))}
          {onOpenLearn && (
            <button
              type="button"
              className="tour-menu-item tour-menu-learn"
              role="menuitem"
              onClick={onOpenLearn}
            >
              <span className="tour-menu-name">Open Learn tab →</span>
              <span className="tour-menu-summary">
                Plain-English guides and examples.
              </span>
            </button>
          )}
        </div>
      )}
    </div>
  );
}
