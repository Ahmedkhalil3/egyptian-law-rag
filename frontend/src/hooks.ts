import { useCallback, useEffect, useState } from "react";
import { dictionaries, type Language } from "./i18n";

type Theme = "light" | "dark";

function readStored<T>(key: string, fallback: () => T): T {
  try {
    const stored = window.localStorage.getItem(key);
    return stored === null ? fallback() : (JSON.parse(stored) as T);
  } catch {
    return fallback();
  }
}

/** A value that is remembered from one visit to the next. */
function useStoredState<T>(key: string, fallback: () => T) {
  const [value, setValue] = useState<T>(() => readStored(key, fallback));
  useEffect(() => {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Storage is blocked or full: the choice then lasts for this visit only.
    }
  }, [key, value]);
  return [value, setValue] as const;
}

/** Light or dark. The first visit follows the system setting; later ones remember the choice. */
export function useTheme() {
  const [theme, setTheme] = useStoredState<Theme>("theme", () =>
    window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light",
  );
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);
  const toggle = useCallback(
    () => setTheme((previous) => (previous === "dark" ? "light" : "dark")),
    [setTheme],
  );
  return [theme, toggle] as const;
}

/** The language of the interface. It also sets the direction of the whole page. */
export function useLanguage() {
  const [stored, setStored] = useStoredState<Language>("language", () => "ar");
  // Anything that is not "en" is Arabic, so a damaged stored value cannot break the page.
  const language: Language = stored === "en" ? "en" : "ar";
  useEffect(() => {
    const strings = dictionaries[language];
    const other = dictionaries[language === "ar" ? "en" : "ar"];
    document.documentElement.lang = strings.htmlLang;
    document.documentElement.dir = strings.dir;
    document.title = `${strings.appName} · ${other.appName}`;
  }, [language]);
  const toggle = useCallback(
    () => setStored((previous) => (previous === "en" ? "ar" : "en")),
    [setStored],
  );
  return [language, toggle] as const;
}

/* A screen wide enough to show the list of chats next to the conversation. The same
   width is written in styles.css, under "narrow screens". */
export const WIDE_SCREEN = "(min-width: 861px)";

/** Whether the list of chats is shown. The first visit follows the width of the screen:
 *  shown where there is room for it beside the conversation, hidden on a phone. Later
 *  visits remember the choice. */
export function useSidebar() {
  const [open, setOpen] = useStoredState<boolean>(
    "sidebar",
    () => window.matchMedia?.(WIDE_SCREEN)?.matches ?? true,
  );
  const toggle = useCallback(() => setOpen((previous) => !previous), [setOpen]);
  return [open, toggle, setOpen] as const;
}
