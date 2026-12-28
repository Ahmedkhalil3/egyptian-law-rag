import { useCallback, useEffect, useRef, useState } from "react";
import { api, type Stage } from "./api";
import { Composer, MessageList, Sidebar } from "./components/Chat";
import { MoonIcon, SidebarIcon, SunIcon } from "./components/Icons";
import { WIDE_SCREEN, useLanguage, useSidebar, useTheme } from "./hooks";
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
  // The reply while the server writes it: the step the turn is on, and the text so far.
  const [writing, setWriting] = useState<{ stage: Stage; text: string } | null>(null);
  // The message is what went wrong; "text" is the message that was not sent, if any.
  const [failure, setFailure] = useState<{ message: string; text: string } | null>(null);
  // The list of chats: shown or hidden, remembered from one visit to the next.
  const [sidebarOpen, toggleSidebar, setSidebarOpen] = useSidebar();

  // Changes whenever the user opens or starts another conversation. A reply that arrives
  // after the user has moved on must not land in the conversation now on screen.
  const view = useRef(0);

  const refreshList = useCallback(async () => {
    setConversations(await api.listConversations());
  }, []);

  useEffect(() => {
    refreshList().catch(() => setConversations([]));
  }, [refreshList]);

  // Control + B (Command + B on a Mac) shows or hides the list of chats, as in most chat
  // apps. Escape hides it where it lies over the conversation, on a phone.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key.toLowerCase() === "b" && (event.ctrlKey || event.metaKey) && !event.altKey) {
        event.preventDefault();
        toggleSidebar();
      } else if (event.key === "Escape" && sidebarOpen && !window.matchMedia(WIDE_SCREEN).matches) {
        setSidebarOpen(false);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [sidebarOpen, toggleSidebar, setSidebarOpen]);

  // On a phone the list lies over the conversation, so it goes away once a chat is chosen
  // or the rest of the page is touched. On a wide screen it stays until it is hidden.
  const dismissSidebar = () => {
    if (!window.matchMedia(WIDE_SCREEN).matches) setSidebarOpen(false);
  };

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
    // False once the user has opened another conversation: the text that is still
    // coming must not be shown there. The reply is saved on the server either way.
    const here = () => view.current === startedIn;
    try {
      if (!id) id = (await api.createConversation()).id;
      const reply = await api.streamMessage(id, content, {
        onStage: (stage) => {
          if (here()) setWriting((before) => ({ stage, text: before?.text ?? "" }));
        },
        onText: (text) => {
          if (here()) {
            setWriting((before) => ({
              stage: before?.stage ?? "answering",
              text: (before?.text ?? "") + text,
            }));
          }
        },
      });
      if (here()) {
        // The whole reply takes the place of the text that was being written, in the
        // same moment: there is no blink between the two.
        setCurrent((shown) => ({ ...shown, id, messages: [...shown.messages, reply] }));
      }
      setWriting(null);
      // The list shows the new title and time.
      await refreshList();
    } catch (problem) {
      if (here()) {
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
      setWriting(null);
      setPending(false);
    }
  };

  // The name of the shortcut is written in the tooltip, the way the user's system writes it.
  const shortcut = /Mac|iPhone|iPad/.test(navigator.platform) ? "⌘B" : "Ctrl+B";
  const sidebarLabel = sidebarOpen ? strings.hideSidebar : strings.showSidebar;

  return (
    <div className={`app${sidebarOpen ? "" : " sidebar-closed"}`}>
      <Sidebar
        conversations={conversations}
        currentId={current.id}
        open={sidebarOpen}
        strings={strings}
        language={language}
        onNew={() => show(NEW_CHAT)}
        onOpen={openConversation}
        onDelete={deleteConversation}
        onClose={dismissSidebar}
      />

      <main className="chat">
        <header>
          <button
            className="icon-button menu-button"
            aria-label={sidebarLabel}
            title={`${sidebarLabel} (${shortcut})`}
            aria-controls="sidebar"
            aria-expanded={sidebarOpen}
            onClick={toggleSidebar}
          >
            <SidebarIcon />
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
          writing={writing}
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
