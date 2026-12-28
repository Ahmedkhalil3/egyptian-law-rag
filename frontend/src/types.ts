/* What the server sends and takes. The names are the ones the Python side uses. */

export type Role = "user" | "assistant";

export type LawStatus = "in_force" | "repealed" | "superseded" | "amended";

export interface Source {
  id: string;
  citation_ar: string;
  citation_en: string;
  chapter: string;
  text: string;
  url: string;
  law_status: LawStatus;
  rank: number;
  score: number;
}

export interface Message {
  role: Role;
  content: string;
  at: string;
  /* Only a reply from the assistant has these. */
  found?: boolean | null;
  needs_details?: boolean | null;
  search_query?: string | null;
  sources?: Source[] | null;
  model?: string | null;
  prompt_tokens?: number | null;
  completion_tokens?: number | null;
}

export interface ConversationSummary {
  id: string;
  title: string;
  updated_at: string;
  message_count: number;
}

export interface Conversation {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: Message[];
}
