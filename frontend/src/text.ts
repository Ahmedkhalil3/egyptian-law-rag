/* Small pieces of text handling: the language of the interface, titles and times. */

import type { Language } from "./i18n";

const TITLE_LENGTH = 48;

/** The first line of a message, shortened: what a conversation is called until the server names it. */
export function titleOf(text: string): string {
  const line = text.split("\n")[0]?.replace(/\s+/g, " ").trim() ?? "";
  return line.length > TITLE_LENGTH ? `${line.slice(0, TITLE_LENGTH - 1).trimEnd()}…` : line;
}

/** "الآن", "منذ 5 دقائق", "yesterday": how long ago something happened. */
export function relativeTime(iso: string, language: Language, justNow: string): string {
  const seconds = Math.max(0, Math.round((Date.now() - new Date(iso).getTime()) / 1000));
  const units: [Intl.RelativeTimeFormatUnit, number][] = [
    ["year", 31_536_000],
    ["month", 2_592_000],
    ["week", 604_800],
    ["day", 86_400],
    ["hour", 3_600],
    ["minute", 60],
  ];
  const unit = units.find(([, secondsInUnit]) => seconds >= secondsInUnit);
  if (!unit) return justNow;
  const [name, secondsInUnit] = unit;
  return new Intl.RelativeTimeFormat(language, { numeric: "auto" }).format(
    -Math.round(seconds / secondsInUnit),
    name,
  );
}

export function formatNumber(value: number, language: Language): string {
  return new Intl.NumberFormat(language).format(value);
}
