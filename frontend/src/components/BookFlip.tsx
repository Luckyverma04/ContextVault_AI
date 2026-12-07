import { useEffect, useState } from 'react';

const pages = [0, 1, 2, 3, 4];

function Lines() {
  return <span className="book-lines" aria-hidden="true" />;
}

export function BookFlip({ sources }: { sources: string[] }) {
  const [step, setStep] = useState(0);
  const captions = [
    'Opening your vault…',
    ...sources.slice(0, 8).map(name => `Reading ${name}…`),
    'Finding the best passages…',
    'Checking page numbers and timestamps…',
    'Writing your answer…',
  ];
  useEffect(() => {
    const timer = window.setInterval(() => setStep(value => value + 1), 1700);
    return () => window.clearInterval(timer);
  }, []);
  const caption = captions[step % captions.length];

  return <div className="book-scene" role="status" aria-live="polite" aria-label="Reading your documents">
    <div className="book" aria-hidden="true">
      <span className="book-cover" />
      <span className="book-base book-base-left"><Lines /></span>
      <span className="book-base book-base-right"><Lines /></span>
      {pages.map(index => <span key={index} className="book-page" style={{ animationDelay: `${index * 0.75}s`, zIndex: 10 - index }}>
        <span className="book-face book-front"><Lines /></span>
        <span className="book-face book-back"><Lines /></span>
      </span>)}
      <span className="book-spine" />
    </div>
    <p className="book-caption" key={caption}>{caption}</p>
  </div>;
}