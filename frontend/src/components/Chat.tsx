import { useEffect, useRef, useState } from "react";
import Markdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import type { Language, UiStrings } from "../i18n";
import type { Stage } from "../api";
import { formatNumber, relativeTime } from "../text";
import type { ConversationSummary, LawStatus, Message, Source } from "../types";
import { ArrowUpIcon, PlusIcon, ScaleIcon, TrashIcon } from "./Icons";

/* ------------------------------------------------------------------ sidebar */

interface SidebarProps {
  conversations: ConversationSummary[];
  currentId: string;
  open: boolean;
  strings: UiStrings;
  language: Language;
  onNew: () => void;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
  onClose: () => void;
}

export function Sidebar({
  conversations,
  currentId,
  open,
  strings,
  language,
  onNew,
  onOpen,
  onDelete,
  onClose,
}: SidebarProps) {
  return (
    <>
      {open && (
        <button className="scrim" aria-label={strings.closeMenu} onClick={onClose} />
      )}
      <aside
        id="sidebar"
        className={`sidebar${open ? " open" : ""}`}
        aria-label={strings.recent}
        // Hidden, the list is also out of reach of the keyboard and of screen readers.
        inert={!open}
      >
        <div className="brand">
          <img src="/favicon.svg" alt="" width="38" height="38" />
          <div>
            <strong>{strings.appName}</strong>
            <span>{strings.tagline}</span>
          </div>
        </div>

        <button
          className="new-chat"
          onClick={() => {
            onNew();
            onClose();
          }}
        >
          <PlusIcon />
          {strings.newChat}
        </button>

        <nav>
          <h2>{strings.recent}</h2>
          {conversations.length === 0 ? (
            <p className="empty-note">{strings.noConversations}</p>
          ) : (
            <ul className="chat-list">
              {conversations.map((conversation) => (
                <li
                  key={conversation.id}
                  className={`item${conversation.id === currentId ? " active" : ""}`}
                >
                  <button
                    className="open"
                    aria-current={conversation.id === currentId ? "page" : undefined}
                    onClick={() => {
                      onOpen(conversation.id);
                      onClose();
                    }}
                  >
                    <span className="title">{conversation.title || strings.untitled}</span>
                    <span className="time">
                      {relativeTime(conversation.updated_at, language, strings.justNow)}
                    </span>
                  </button>
                  <button
                    className="delete"
                    aria-label={strings.delete}
                    title={strings.delete}
                    onClick={() => onDelete(conversation.id)}
                  >
                    <TrashIcon />
                  </button>
                </li>
              ))}
            </ul>
          )}
        </nav>

        <p className="sidebar-note">{strings.disclaimer}</p>
      </aside>
    </>
  );
}

/* ----------------------------------------------------------------- composer */

interface ComposerProps {
  value: string;
  strings: UiStrings;
  disabled: boolean;
  onChange: (value: string) => void;
  onSend: (text: string) => void;
}

export function Composer({ value, strings, disabled, onChange, onSend }: ComposerProps) {
  const field = useRef<HTMLTextAreaElement>(null);
  const canSend = !disabled && value.trim().length > 0;

  // The box grows with what is written, up to a point, and then scrolls.
  useEffect(() => {
    const element = field.current;
    if (!element) return;
    element.style.height = "auto";
    element.style.height = `${Math.min(element.scrollHeight, 200)}px`;
  }, [value]);

  const submit = () => {
    if (canSend) onSend(value);
  };
  return (
    <>
      <form
        className="composer"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
      >
        <textarea
          ref={field}
          rows={1}
          value={value}
          dir="auto"
          enterKeyHint="send"
          placeholder={strings.placeholder}
          aria-label={strings.placeholder}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={(event) => {
            // Enter sends and Shift + Enter starts a new line. While a keyboard is still
            // composing a character, Enter belongs to the keyboard.
            if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
              event.preventDefault();
              submit();
            }
          }}
        />
        <button type="submit" className="send" aria-label={strings.send} disabled={!canSend}>
          <ArrowUpIcon />
        </button>
      </form>
      <p className="hint">{strings.composerHint}</p>
    </>
  );
}

/* ------------------------------------------------------------- the messages */

interface MessageListProps {
  messages: Message[];
  pending: boolean;
  /* The reply that is being written on the server: its step and its text so far. */
  writing: { stage: Stage; text: string } | null;
  strings: UiStrings;
  language: Language;
  onSuggest: (text: string) => void;
}

export function MessageList({ messages, pending, writing, strings, language, onSuggest }: MessageListProps) {
  const newest = useRef<HTMLDivElement>(null);

  // Keep the newest message in view, also while a reply grows.
  useEffect(() => {
    newest.current?.scrollIntoView({ block: "end" });
  }, [messages.length, pending, writing?.text]);

  return (
    <div className="messages">
      <div className="thread">
        {messages.length === 0 && !pending && (
          <Welcome strings={strings} onSuggest={onSuggest} />
        )}
        {messages.map((message, index) => (
          <MessageView key={index} message={message} strings={strings} language={language} />
        ))}
        {writing?.text ? (
          // The text so far is shown as the message it is going to be. It has the key
          // of that message, so that the whole reply takes its place without a jump.
          <MessageView
            key={messages.length}
            message={{ role: "assistant", content: writing.text, at: "" }}
            strings={strings}
            language={language}
            writing
          />
        ) : (
          pending && (
            <TypingIndicator
              text={writing?.stage === "answering" ? strings.stages[1] : strings.stages[0]}
            />
          )
        )}
        <div ref={newest} />
      </div>
    </div>
  );
}

function Welcome({ strings, onSuggest }: { strings: UiStrings; onSuggest: (text: string) => void }) {
  return (
    <div className="welcome">
      <img className="mark" src="/favicon.svg" alt="" width="64" height="64" />
      <h1>{strings.welcomeTitle}</h1>
      <p>{strings.welcomeText}</p>
      <div className="suggestions">
        {strings.suggestions.map((suggestion) => (
          <button key={suggestion} className="suggestion" dir="auto" onClick={() => onSuggest(suggestion)}>
            {suggestion}
          </button>
        ))}
      </div>
    </div>
  );
}

/** What the assistant shows while it works on a reply that has no text yet: three dots,
 *  and the step the server says the turn is on. */
function TypingIndicator({ text }: { text: string }) {
  return (
    <div className="message assistant" role="status">
      <div className="avatar" aria-hidden="true">
        <ScaleIcon width="18" height="18" />
      </div>
      <div className="dots" aria-hidden="true">
        <i />
        <i />
        <i />
      </div>
      <span className="stage">{text}</span>
    </div>
  );
}

// Every block at the top level of a reply takes the direction of its own text, so an
// Arabic list keeps its numbers on the right and an English list on the left.
// ("node" is the tree the Markdown came from; the page has no use for it.)
const components: Components = {
  p: ({ node, ...props }) => <p dir="auto" {...props} />,
  ol: ({ node, ...props }) => <ol dir="auto" {...props} />,
  ul: ({ node, ...props }) => <ul dir="auto" {...props} />,
  h1: ({ node, ...props }) => <h1 dir="auto" {...props} />,
  h2: ({ node, ...props }) => <h2 dir="auto" {...props} />,
  h3: ({ node, ...props }) => <h3 dir="auto" {...props} />,
  blockquote: ({ node, ...props }) => <blockquote dir="auto" {...props} />,
  table: ({ node, ...props }) => <table dir="auto" {...props} />,
  a: ({ node, href, children, ...props }) => (
    <a href={href} target="_blank" rel="noopener noreferrer" {...props}>
      {children}
    </a>
  ),
};

function MessageView({
  message,
  strings,
  language,
  writing = false,
}: {
  message: Message;
  strings: UiStrings;
  language: Language;
  /* True while the text is still coming: then only the text is shown. */
  writing?: boolean;
}) {
  if (message.role === "user") {
    return (
      <article className="message user">
        <div className="bubble" dir="auto">
          {message.content}
        </div>
      </article>
    );
  }
  const sources = message.sources ?? [];
  const tokens = (message.prompt_tokens ?? 0) + (message.completion_tokens ?? 0);
  return (
    <article
      className="message assistant"
      aria-busy={writing || undefined}
      aria-label={writing ? strings.stages[2] : undefined}
    >
      <div className="avatar" aria-hidden="true">
        <ScaleIcon width="18" height="18" />
      </div>
      <div className="bubble">
        <div className={writing ? "prose writing" : "prose"}>
          <Markdown remarkPlugins={[remarkGfm]} components={components}>
            {message.content}
          </Markdown>
        </div>
        {!writing && (
          <>
            <div className="meta">
              <span className={`chip ${message.found === false ? "warn" : "ok"}`}>
                {message.found === false ? strings.notFound : strings.found}
              </span>
              {message.needs_details && <span className="chip">{strings.needsDetails}</span>}
              {message.search_query && (
                <span className="chip quiet">
                  {strings.searchedFor}: <i>{message.search_query}</i>
                </span>
              )}
              {tokens > 0 && (
                <span className="chip quiet">
                  {formatNumber(tokens, language)} {strings.tokens}
                </span>
              )}
            </div>
            {sources.length > 0 && <Sources sources={sources} strings={strings} />}
          </>
        )}
      </div>
    </article>
  );
}

/** The articles a reply relied on: open by default, since they are the point of the answer. */
function Sources({ sources, strings }: { sources: Source[]; strings: UiStrings }) {
  const [open, setOpen] = useState(true);
  return (
    <details className="sources" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>
        {strings.sources} · {sources.length}
      </summary>
      {sources.map((source, index) => (
        <SourceCard key={source.id} source={source} strings={strings} first={index === 0} />
      ))}
    </details>
  );
}

/** One article. The first of a reply shows its text at once; the others wait to be opened. */
function SourceCard({
  source,
  strings,
  first,
}: {
  source: Source;
  strings: UiStrings;
  first: boolean;
}) {
  const [open, setOpen] = useState(first);
  const statusLabel: Record<LawStatus, string> = {
    in_force: strings.inForce,
    repealed: strings.repealed,
    superseded: strings.superseded,
    amended: strings.amended,
  };
  return (
    <details className="source" open={open} onToggle={(event) => setOpen(event.currentTarget.open)}>
      <summary>
        <span className="citation" dir="rtl" lang="ar">
          {source.citation_ar}
        </span>
        <span className={`pill ${source.law_status}`}>{statusLabel[source.law_status]}</span>
      </summary>
      <div className="source-body">
        <div className="en" dir="ltr">
          {source.citation_en}
        </div>
        {source.chapter && (
          <div className="chapter" dir="rtl">
            {source.chapter}
          </div>
        )}
        <p className="text" dir="rtl">
          {source.text}
        </p>
        <a href={source.url} target="_blank" rel="noopener noreferrer">
          {strings.openSource}
        </a>
      </div>
    </details>
  );
}
