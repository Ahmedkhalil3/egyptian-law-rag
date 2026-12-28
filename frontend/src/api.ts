/* Calls to the Python server. */

import type { Conversation, ConversationSummary, Message } from "./types";

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function request<T>(url: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", ...init.headers },
  });
  if (!response.ok) {
    throw new ApiError(await describe(response), response.status);
  }
  // A deletion answers with "no content".
  return (response.status === 204 ? undefined : await response.json()) as T;
}

async function describe(response: Response): Promise<string> {
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
  } catch {
    // The answer was not JSON; the status text is all there is.
  }
  return `${response.status} ${response.statusText}`.trim();
}

export const api = {
  listConversations: () => request<ConversationSummary[]>("/api/conversations"),

  createConversation: () =>
    request<Conversation>("/api/conversations", { method: "POST" }),

  getConversation: (id: string) => request<Conversation>(`/api/conversations/${id}`),

  deleteConversation: (id: string) =>
    request<void>(`/api/conversations/${id}`, { method: "DELETE" }),

  sendMessage: (id: string, content: string) =>
    request<Message>(`/api/conversations/${id}/messages`, {
      method: "POST",
      body: JSON.stringify({ content }),
    }),
};
