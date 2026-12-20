-- The Markdown report uses a thematic break between its four sections.
function HorizontalRule()
  return pandoc.RawBlock("latex", "\\clearpage")
end

-- Keep source links usable when the PDF is downloaded on its own.
function Link(link)
  if not link.target:match("^[%a][%w+.-]*:") and not link.target:match("^#") then
    local path = ("docs/" .. link.target):gsub("^docs/%.%./", "")
    link.target = "https://github.com/yanqiyao1/featureguard/blob/main/" .. path
    return link
  end
end

-- Pandoc estimates pipe-table widths from the separator row. Allocate extra
-- space for prose, especially in tables with a short mathematical first column.
local widths = {
  ["讲次"] = {0.17, 0.36, 0.47},
  ["分量"] = {0.10, 0.44, 0.46},
  ["表达式"] = {0.36, 0.64},
  ["程序组"] = {0.61, 0.15, 0.12, 0.12},
}

function Table(tbl)
  local first = tbl.head.rows[1].cells[1].contents
  local layout = widths[pandoc.utils.stringify(first)]
  if layout and #layout == #tbl.colspecs then
    for i, width in ipairs(layout) do
      tbl.colspecs[i][2] = width
    end
    return tbl
  end
end
