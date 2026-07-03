# Patch Manual PDF / Exportador Institucional

Correções aplicadas:

1. Corrigido erro:
   `'str' object has no attribute 'mkdir'`

   Causa: `PDFExportConfig.output_dir` recebia uma string vinda do `filedialog`, mas o exportador chamava `.mkdir()` como se fosse `Path`.

   Correção: `PDFExportConfig.__post_init__()` converte `output_dir` para `Path` automaticamente.

2. Corrigida dependência desnecessária de `customtkinter` no exportador PDF.
   O módulo `reports/pdf_exporter.py` agora possui fallback de paleta `P`, permitindo uso headless.

3. Corrigido erro potencial com `np.ndarray` vazio em histórico de preços.

4. Corrigido risco de `LayoutError` do ReportLab com gráficos altos demais.
   `_chart_image()` agora preserva proporção e limita altura máxima em página A4.

Validação realizada no ambiente:
- `python -m compileall` OK.
- `InstitutionalPDFExporter.export_manual()` gerou PDF de teste com sucesso.
- `InstitutionalPDFExporter.export()` gerou PDF institucional de teste com sucesso.

