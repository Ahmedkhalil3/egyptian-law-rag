# The chat interface

A conversation, not a form. It is a React page (`frontend/`) talking to a small FastAPI
server (`egyptian_law_rag/web.py`).

```bash
uv run python -m egyptian_law_rag.web                  # http://127.0.0.1:8000
uv run python -m egyptian_law_rag.web --port 8001
```

Stop it with Control + C before starting it again, or the port is still taken.

## One turn of a conversation

```
دلوقتي أنا مديري رفدني، أعمل إيه؟
assistant: بشكل عام، مدير المنشأة ما يقدرش يوقّع جزاء الفصل بنفسه؛ الاختصاص بتوقيع الفصل
           للمحكمة العمالية المختصة… (المادة 148)
           هل صدر قرار فصل من محكمة عمالية، ولا مديرك هو اللي قال لك إنك مرفود؟
           وإيه السبب اللي قالوه لك؟
لأ، مفيش عقد مكتوب، واشتغلت عنده سنتين
assistant: بما إن مفيش عقد مكتوب، فالعقد يُعتبر غير محدد المدة من بدايته (المادة 88)…
           من حقك تعويض لا يقل عن أجر شهرين عن كل سنة خدمة… (المادة 165)
```

This is the conversation of `docs/screenshots/chat-ar.png`, as the model wrote it.

Every message goes through three steps:

1. **Rewrite.** A message in a chat is rarely a full question: "لا، مفيش عقد" means nothing
   on its own. The model turns it, with the conversation so far, into one search query that
   stands on its own, in formal Arabic or in English.
2. **Search**, with that query.
3. **Answer**, with the last twelve messages of the conversation and the found articles. When
   the answer would change with a fact the user has not given (a written contract, years of
   service, the reason for a dismissal), the assistant says what the law provides in general
   and asks for it, in at most two questions. It never asks twice for something the user
   already said.

Each message makes two calls to the model, so it costs about twice what the `answer` command
costs.

## What the page has

- A list of past conversations, which are kept on disk as one JSON file each and can be
  reopened or deleted. The list can be shown or hidden with the button at the top or with
  Control + B (Command + B on a Mac); the first visit follows the width of the screen, and
  later visits remember the choice. On a phone it lies over the conversation and closes on
  Escape, on a touch outside, or after a chat is chosen.
- Arabic or English for the interface, with the whole page changing direction. Each message
  takes the direction of its own text, so an English answer reads correctly inside an Arabic
  conversation.
- The articles a reply relied on, the first one shown open, with the law's status and a link
  to the source.
- Light and dark themes, and a layout for phone screens.
- If a message fails, it comes back with the reason and a way to try again.
- The reply is shown while it is written. Until the first word, the page says which step the
  turn is on, as the server reports it; then the text grows until the whole reply, with its
  sources, takes its place.

## The server

| Route | What it does |
| --- | --- |
| `GET /api/conversations` | lists the conversations |
| `POST /api/conversations` | starts one |
| `GET /api/conversations/{id}` | shows one with its messages |
| `DELETE /api/conversations/{id}` | deletes one |
| `POST /api/conversations/{id}/messages` | sends a message and returns the whole reply once it is written |
| `POST /api/conversations/{id}/stream` | the same, as it is written: pieces saying which step the turn is on, then the text piece by piece, then the whole reply |

Only one message is answered at a time. A message that waited for another to be answered
reads the conversation again before it starts, or saving it would erase the earlier exchange.

## How the reply arrives while it is written

The model is asked for a streamed answer, so the server receives the JSON of the reply in
pieces instead of all at once. A piece that ends inside the answer cannot be read as JSON, so
`answering.py` cuts the text of the answer out of it by hand and gives only what is new: an
Arabic letter that arrives as an escape cut in half waits for its other half. The server
passes each piece to the page over the same open request, in the form browsers read back
(server-sent events), and saves the reply when it is complete. One detail is easy to miss
there: the token counts are not sent with a streamed reply unless they are asked for.

## To change the page

Run the server with `--no-browser`, and in another terminal `cd frontend && npm run dev`: the
page then reloads as you save.
