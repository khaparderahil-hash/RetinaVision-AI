import nbformat as nbf

def convert_py_to_ipynb(py_file, ipynb_file):
    with open(py_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    cells = content.split('# %%')
    
    nb = nbf.v4.new_notebook()
    
    for cell in cells:
        cell = cell.strip()
        if not cell:
            continue
        
        if cell.startswith('[markdown]'):
            # It's a markdown cell
            lines = cell.split('\n')[1:] # remove the [markdown] line
            # remove the leading '# ' from markdown lines
            md_lines = []
            for line in lines:
                if line.startswith('# '):
                    md_lines.append(line[2:])
                elif line == '#':
                    md_lines.append('')
                else:
                    md_lines.append(line)
            nb.cells.append(nbf.v4.new_markdown_cell('\n'.join(md_lines)))
        else:
            # It's a code cell
            nb.cells.append(nbf.v4.new_code_cell(cell))
            
    with open(ipynb_file, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)

if __name__ == "__main__":
    convert_py_to_ipynb('colab/train_efficientnet.py', 'local_train.ipynb')
    print("Conversion complete!")
