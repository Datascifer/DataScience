import "./style.css";
export const metadata = { title: "Current | Portfolio report" };
export default function Root({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="bg-slate-50 text-slate-900 antialiased tabular-nums">
        {children}
      </body>
    </html>
  );
}
