local function has_class(el, class)
  return el.classes:includes(class)
end

local function typst(blocks)
  return pandoc.write(pandoc.Pandoc(blocks), 'typst', {wrap_text = 'none'})
end

local function quoted(value)
  return '"' .. value:gsub('\\', '\\\\'):gsub('"', '\\"') .. '"'
end

function Div(el)
  if has_class(el, 'proposal-card') then
    local header, body = pandoc.Blocks({}), pandoc.Blocks({})
    for i, block in ipairs(el.content) do
      if i <= 2 then header:insert(block) else body:insert(block) end
    end
    return pandoc.RawBlock('typst', '#proposal-card([\n' .. typst(header) .. '\n], [\n' .. typst(body) .. '\n])')
  end
  if has_class(el, 'report-figure') or has_class(el, 'report-table') then
    local caption, contents, image = pandoc.Blocks({}), pandoc.Blocks({}), nil
    for _, block in ipairs(el.content) do
      if block.t == 'Div' and has_class(block, 'report-caption') then
        caption = block.content
      else
        contents:insert(block)
      end
    end
    el:walk({Image = function(im) image = im end})
    if image then
      return pandoc.RawBlock('typst', '#report-figure(' .. quoted(el.identifier) .. ', ' .. quoted(image.src) .. ', [\n' .. typst(caption) .. '\n])')
    end
    return pandoc.RawBlock('typst', '#report-table(' .. quoted(el.identifier) .. ', [\n' .. typst(contents) .. '\n], [\n' .. typst(caption) .. '\n])')
  end
end

function Table(el)
  local widths = #el.colspecs == 4 and {0.18, 0.13, 0.42, 0.27} or {0.24, 0.12, 0.18, 0.36, 0.10}
  for i, spec in ipairs(el.colspecs) do
    spec[2] = widths[i] or 0
    spec[1] = #el.colspecs == 4 and 'AlignLeft' or ((i == 1 or i == 4) and 'AlignLeft' or 'AlignCenter')
  end
  return el
end

function Para(el)
  local value = pandoc.utils.stringify(el.content)
  if value == 'Design and comparisons' or value == 'Measurements and interpretation' or value == 'Relevance' then
    return pandoc.RawBlock('typst', '#block(sticky: true, breakable: false)[' .. typst({el}) .. ']')
  end
end

function Header(el)
  local title = pandoc.utils.stringify(el.content)
  if title == 'References' or title:match('^6%.7 ') then
    return {pandoc.RawBlock('typst', '#pagebreak()'), el}
  end
end

function OrderedList(el)
  local references = false
  el:walk({Span = function(span)
    if span.identifier:match('^ref%-') then references = true end
  end})
  if references then
    local items = {}
    for _, item in ipairs(el.content) do
      table.insert(items, '[#block(breakable: false)[\n' .. typst(item) .. '\n]]')
    end
    return pandoc.RawBlock('typst', '#enum(start: ' .. el.start .. ',\n' .. table.concat(items, ',\n') .. '\n)')
  end
end
