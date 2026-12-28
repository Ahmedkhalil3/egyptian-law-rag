/* Everything the interface says, in its two languages. */

export type Language = "ar" | "en";

export interface UiStrings {
  dir: "rtl" | "ltr";
  htmlLang: "ar" | "en";
  appName: string;
  tagline: string;
  newChat: string;
  recent: string;
  noConversations: string;
  untitled: string;
  welcomeTitle: string;
  welcomeText: string;
  suggestions: readonly string[];
  placeholder: string;
  send: string;
  composerHint: string;
  /** What the assistant says while it works, one after the other. */
  stages: readonly string[];
  sources: string;
  searchedFor: string;
  found: string;
  notFound: string;
  needsDetails: string;
  tokens: string;
  openSource: string;
  inForce: string;
  repealed: string;
  superseded: string;
  amended: string;
  delete: string;
  confirmDelete: string;
  error: string;
  retry: string;
  disclaimer: string;
  showSidebar: string;
  hideSidebar: string;
  closeMenu: string;
  toDark: string;
  toLight: string;
  /** The name of the other language, written in that language. */
  otherLanguage: string;
  justNow: string;
}

const ar: UiStrings = {
  dir: "rtl",
  htmlLang: "ar",
  appName: "مساعد القانون المصري",
  tagline: "العمل · التأمينات · الدستور",
  newChat: "محادثة جديدة",
  recent: "المحادثات",
  noConversations: "محادثاتك هتظهر هنا",
  untitled: "محادثة جديدة",
  welcomeTitle: "ازاي أقدر أساعدك النهارده؟",
  welcomeText:
    "اسأل بالعربي أو بالإنجليزي. الإجابة من نص القانون، مع ذكر المادة اللي اعتمدت عليها.",
  suggestions: [
    "دلوقتي أنا مديري رفدني، أعمل إيه؟",
    "كم يوم الإجازة السنوية للعامل؟",
    "ساعات العمل القانونية كام في الأسبوع؟",
    "ما الحقوق اللي يكفلها الدستور للتعليم؟",
  ],
  placeholder: "اكتب سؤالك…",
  send: "إرسال",
  composerHint: "Enter للإرسال · Shift + Enter لسطر جديد",
  stages: ["ببحث في القانون…", "بقرأ نصوص المواد…", "بكتب الإجابة…"],
  sources: "المصادر",
  searchedFor: "بحثت عن",
  found: "لقيت في القانون",
  notFound: "مش موجود في القوانين المحملة",
  needsDetails: "محتاج تفاصيل منك",
  tokens: "رمز",
  openSource: "افتح المادة في مصدرها",
  inForce: "ساري",
  repealed: "ملغى",
  superseded: "مستبدل",
  amended: "معدَّل",
  delete: "حذف المحادثة",
  confirmDelete: "تحذف المحادثة دي؟",
  error: "الرسالة ما اتبعتش",
  retry: "حاول تاني",
  disclaimer: "مشروع تعليمي وليس استشارة قانونية. راجع النص في مصدره الرسمي.",
  showSidebar: "إظهار المحادثات",
  hideSidebar: "إخفاء المحادثات",
  closeMenu: "إغلاق القائمة",
  toDark: "الوضع الليلي",
  toLight: "الوضع النهاري",
  otherLanguage: "English",
  justNow: "الآن",
};

const en: UiStrings = {
  dir: "ltr",
  htmlLang: "en",
  appName: "Egyptian Law Assistant",
  tagline: "Labour · Social insurance · Constitution",
  newChat: "New chat",
  recent: "Chats",
  noConversations: "Your chats will appear here",
  untitled: "New chat",
  welcomeTitle: "How can I help you today?",
  welcomeText:
    "Ask in Arabic or in English. Every answer comes from the text of the law and names the article it relies on.",
  suggestions: [
    "My boss just fired me. What should I do?",
    "How many days of annual leave does a worker get?",
    "What are the legal working hours per week?",
    "What does the Constitution guarantee for education?",
  ],
  placeholder: "Type your question…",
  send: "Send",
  composerHint: "Enter to send · Shift + Enter for a new line",
  stages: ["Searching the law…", "Reading the articles…", "Writing the answer…"],
  sources: "Sources",
  searchedFor: "Searched for",
  found: "Found in the law",
  notFound: "Not in the loaded laws",
  needsDetails: "Needs details from you",
  tokens: "tokens",
  openSource: "Open the article at its source",
  inForce: "In force",
  repealed: "Repealed",
  superseded: "Superseded",
  amended: "Amended",
  delete: "Delete chat",
  confirmDelete: "Delete this chat?",
  error: "Your message could not be sent",
  retry: "Try again",
  disclaimer: "A study project, not legal advice. Check the text at its official source.",
  showSidebar: "Show chats",
  hideSidebar: "Hide chats",
  closeMenu: "Close menu",
  toDark: "Switch to dark mode",
  toLight: "Switch to light mode",
  otherLanguage: "العربية",
  justNow: "Just now",
};

export const dictionaries: Record<Language, UiStrings> = { ar, en };
