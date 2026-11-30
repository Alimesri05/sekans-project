/** @type {import('tailwindcss').Config} */
module.exports = {
  darkMode: "class",
  // هر کلاسی که در این فایل‌ها نوشته شود (از جمله داخل قالب‌های JS) در styles.css ساخته می‌شود
  content: ["./index.html", "./js/**/*.js"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Vazirmatn", "Tahoma", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};
