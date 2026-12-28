import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { Composer, MessageList, Sidebar } from "./components/Chat";
import { MenuIcon, MoonIcon, SunIcon } from "./components/Icons";
import { useLanguage, useTheme } from "./hooks";
import { dictionaries } from "./i18n";
import { titleOf } from "./text";
import type { Conversation, ConversationSummary, Message } from "./types";

// A chat that has not been started on the server yet: it gets an id with its first message.
const NEW_CHAT: Conversation = { id: "", title: "", created_at: "", updated_at: "", messages: [] };

function describe(problem: unknown): string {
  return problem instanceof Error ? problem.message : String(problem);
}

export default function App() {
  const [language, switchLanguage] = useLanguage();
  const [theme, switchTheme] = useTheme();
  const strings = dictionaries[language];

  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [current, setCurrent] = useState<Conversation>(NEW_CHAT);
  const [draft, setDraft] = useState("");
  const [pending, setPending] = useState(false);
  // The message is what went wrong; "text" is the message that was not sent, if any.
  const [failure, setFailure] = useState<{ message: string; text: string } | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);

  // Changes whenever the user opens or starts another conversation. A reply that arrives
  // after the user has moved on must not land in the conversation now on screen.
  const view = useRef(0);

  const refreshList = useCallback(async () => {
    setConversations(await api.listConversations());
  }, []);

  useEffect(() => {
    refreshList().catch(() => setConversations([]));
  }, [refreshList]);

  const show = (conversation: Conversation) => {
    view.current += 1;
    setCurrent(conversation);
    setFailure(null);
  };

  const openConversation = async (id: string) => {
    show(NEW_CHAT);
    try {
      show(await api.getConversation(id));
    } catch (problem) {
      setFailure({ message: describe(problem), text: "" });
    }
  };

  const deleteConversation = async (id: string) => {
    if (!window.confirm(strings.confirmDelete)) return;
    try {
      await api.deleteConversation(id);
      if (id === current.id) show(NEW_CHAT);
      await refreshList();
    } catch (problem) {
      setFailure({ message: describe(problem), text: "" });
    }
  };

  const send = async (text: string) => {
    const content = text.trim();
    if (!content || pending) return;
    const startedIn = view.current;
    const base = current;
    const title = base.title || titleOf(content);
    const mine: Message = { role: "user", content, at: new Date().toISOString() };

    setDraft("");
    setFailure(null);
    setPending(true);
    setCurrent({ ...base, title, messages: [...base.messages, mine] });

    let id = base.id;
    try {
      if (!id) id = (await api.createConversation()).id;
      const reply = await api.sendMessage(id, content);
      if (view.current === startedIn) {
        setCurrent((shown) => ({ ...shown, id, messages: [...shown.messages, reply] }));
      }
      // The reply is saved on the server either way; the list shows the new title and time.
      await refreshList();
    } catch (problem) {
      if (view.current === startedIn) {
        // Take the message back, so that it can be sent again.
        setCurrent((shown) => ({
          ...shown,
          messages: shown.messages.filter((message) => message !== mine),
        }));
        setFailure({ message: describe(problem), text: content });
        // A conversation started for this message would stay empty; remove it.
        if (!base.id && id) await api.deleteConversation(id).catch(() => undefined);
        await refreshList();
      }
    } finally {
      setPending(false);
    }
  };

  return (
    <div className="app">
      <Sidebar
        conversations={conversations}
        currentId={current.id}
        open={menuOpen}
        strings={strings}
        language={language}
        onNew={() => show(NEW_CHAT)}
        onOpen={openConversation}
        onDelete={deleteConversation}
        onClose={() => setMenuOpen(false)}
      />

      <main className="chat">
        <header>
          <button
            className="icon-button menu-button"
            aria-label={strings.menu}
            onClick={() => setMenuOpen(true)}
          >
            <MenuIcon />
          </button>
          <span className="title" title={current.title}>
            {current.title || strings.appName}
          </span>
          <button
            className="icon-button language-button"
            aria-label={strings.otherLanguage}
            title={strings.otherLanguage}
            onClick={switchLanguage}
          >
            {strings.otherLanguage}
          </button>
          <button
            className="icon-button"
            aria-label={theme === "dark" ? strings.toLight : strings.toDark}
            title={theme === "dark" ? strings.toLight : strings.toDark}
            onClick={switchTheme}
          >
            {theme === "dark" ? <SunIcon /> : <MoonIcon />}
          </button>
        </header>

        <MessageList
          messages={current.messages}
          pending={pending}
          strings={strings}
          language={language}
          onSuggest={send}
        />

        <div className="composer-wrap">
          {failure && (
            <div className="error" role="alert">
              <span>
                {failure.text ? `${strings.error}: ` : ""}
                {failure.message}
              </span>
              {failure.text && (
                <button
                  onClick={() => {
                    const again = failure.text;
                    setFailure(null);
                    void send(again);
                  }}
                >
                  {strings.retry}
                </button>
              )}
            </div>
          )}
          <Composer value={draft} strings={strings} disabled={pending} onChange={setDraft} onSend={send} />
        </div>
      </main>
    </div>
  );
}
