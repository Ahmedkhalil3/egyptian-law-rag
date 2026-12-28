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

/** The steps of a turn, as the server names them. */
export type Stage = "searching" | "answering";

export interface ReplyStream {
  /* Called when the turn moves on to a step. */
  onStage?: (stage: Stage) => void;
  /* Called for every new piece of the text of the reply. */
  onText?: (text: string) => void;
}

/** One piece of a streamed reply: "event: kind", then "data: json". */
function readPiece(frame: string): { event: string; data: string } {
  let event = "message";
  const data: string[] = [];
  for (const line of frame.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
  }
  return { event, data: data.join("\n") };
}

export const api = {
  listConversations: () => request<ConversationSummary[]>("/api/conversations"),

  createConversation: () =>
    request<Conversation>("/api/conversations", { method: "POST" }),

  getConversation: (id: string) => request<Conversation>(`/api/conversations/${id}`),

  deleteConversation: (id: string) =>
    request<void>(`/api/conversations/${id}`, { method: "DELETE" }),

  /** Sends a message and gives the reply back while it is written; the promise is
   *  fulfilled with the whole reply once it is complete. */
  streamMessage: async (id: string, content: string, stream: ReplyStream): Promise<Message> => {
    const response = await fetch(`/api/conversations/${id}/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content }),
    });
    if (!response.ok) {
      throw new ApiError(await describe(response), response.status);
    }
    const reader = response.body?.getReader();
    if (!reader) {
      throw new ApiError("This browser cannot show a reply while it is written.", 502);
    }

    // The text is read as it comes, piece by piece. A piece ends with an empty line,
    // and a piece can be cut in half by the network: what is not whole yet waits.
    const decoder = new TextDecoder();
    let waiting = "";
    let reply: Message | undefined;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      waiting += decoder.decode(value, { stream: true });
      let end = waiting.indexOf("\n\n");
      while (end !== -1) {
        const { event, data } = readPiece(waiting.slice(0, end));
        waiting = waiting.slice(end + 2);
        end = waiting.indexOf("\n\n");
        if (event === "stage") {
          stream.onStage?.((JSON.parse(data) as { stage: Stage }).stage);
        } else if (event === "text") {
          stream.onText?.((JSON.parse(data) as { text: string }).text);
        } else if (event === "message") {
          reply = JSON.parse(data) as Message;
        } else if (event === "error") {
          // The reply had started, so the failure comes as a piece and not as a status.
          const { detail } = JSON.parse(data) as { detail?: unknown };
          throw new ApiError(
            typeof detail === "string" ? detail : "The reply could not be written.",
            502,
          );
        }
      }
    }
    if (!reply) {
      throw new ApiError("The connection closed before the reply was complete.", 502);
    }
    return reply;
  },
};
