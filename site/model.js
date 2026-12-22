/* This season's numbers and sentences on the model tab and How it works: every element with
   data-m="name" gets its words from data/model_report.json (export/model_page.py, written by
   model/report_test_to_date.py on every refresh). If the file doesn't load, or is missing a
   name the page asks for, the slots show a dash and the page says so. No old numbers. */
const modelReport = fetch("data/model_report.json")
  .then((r) => (r.ok ? r.json() : Promise.reject(new Error("HTTP " + r.status))))
  .then((m) => {
    const slots = [...document.querySelectorAll("[data-m]")];
    const lost = slots.find((s) => !(s.dataset.m in m.text));
    if (lost) throw new Error("no " + lost.dataset.m);
    slots.forEach((s) => {
      s.textContent = m.text[s.dataset.m];
      if (m.mark.includes(s.dataset.m)) s.classList.add("mark");
    });
    return m;
  });
modelReport.catch(() => {
  document.querySelectorAll("[data-m]").forEach((s) => { s.textContent = "–"; });
  document.querySelectorAll("[data-m-error]").forEach((e) => { e.hidden = false; });
});
