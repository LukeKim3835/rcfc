import { useState } from "react";

/** Accept the bare token or the whole URL that `rcfc serve` prints (…?token=…). */
function tokenFrom(input: string): string {
  const text = input.trim();
  const match = /[?&]token=([^&#\s]+)/.exec(text);
  return match ? decodeURIComponent(match[1]) : text;
}

export function LoginScreen({ onLogin }: { onLogin: (token: string) => void }) {
  const [value, setValue] = useState("");
  return (
    <div className="login">
      <h1>RCFC</h1>
      <p>
        Scan the QR code that <code>rcfc serve</code> prints on the laptop, or paste the URL it prints (or
        just the token from <code>data/app/token.txt</code>).
      </p>
      <p className="muted small">
        On iPhone, an app added to the Home Screen keeps its own storage, so it asks for the token once.
      </p>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          const token = tokenFrom(value);
          if (token) onLogin(token);
        }}
      >
        <input
          value={value}
          onChange={(e) => setValue(e.target.value)}
          placeholder="token or http://…?token=…"
          autoCapitalize="off"
          autoCorrect="off"
          spellCheck={false}
        />
        <button className="primary" type="submit">
          Connect
        </button>
      </form>
    </div>
  );
}
