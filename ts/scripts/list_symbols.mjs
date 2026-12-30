// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Lists declared names for the naming judge. stdin: [{path, source}]; stdout: symbols per file.
import { readFileSync } from "node:fs";
import ts from "typescript";

const CONSTANT_PATTERN = /^[A-Z][A-Z0-9_]*$/;

function hasModifier(node, kind) {
  return ts.getModifiers(node)?.some((modifier) => modifier.kind === kind) ?? false;
}

function isFunctionValue(node) {
  return (
    node !== undefined && (ts.isArrowFunction(node) || ts.isFunctionExpression(node))
  );
}

function listSymbols({ path, source }) {
  const tree = ts.createSourceFile(path, source, ts.ScriptTarget.Latest, true);
  const [problem] = tree.parseDiagnostics;
  if (problem) {
    return { error: ts.flattenDiagnosticMessageText(problem.messageText, " ") };
  }
  const symbols = [];
  const add = (kind, name, scope) => {
    if (!name || !(ts.isIdentifier(name) || ts.isPrivateIdentifier(name))) return;
    if (name.text === "_") return;
    const line = tree.getLineAndCharacterOfPosition(name.getStart(tree)).line + 1;
    const qualifiedName = [...scope, name.text].join(".");
    symbols.push({ kind, name: name.text, qualified_name: qualifiedName, line });
  };
  const addFunction = (node, name, scope) => {
    add("function", name, scope);
    const inner = [...scope, name?.getText(tree) ?? "default"];
    for (const parameter of node.parameters) {
      if (ts.isParameterPropertyDeclaration(parameter, node)) {
        add("attribute", parameter.name, scope);
      } else if (parameter.name.getText(tree) !== "this") {
        add("parameter", parameter.name, inner);
      }
    }
    return inner;
  };
  const visit = (node, scope) => {
    let inner = scope;
    if (
      ts.isClassDeclaration(node) ||
      ts.isInterfaceDeclaration(node) ||
      ts.isTypeAliasDeclaration(node) ||
      ts.isEnumDeclaration(node)
    ) {
      add("class", node.name, scope);
      if (node.name) inner = [...scope, node.name.text];
    } else if (ts.isConstructorDeclaration(node)) {
      // A constructor is named by its class; only its parameters are new names.
      for (const parameter of node.parameters) {
        const isField = ts.isParameterPropertyDeclaration(parameter, node);
        add(isField ? "attribute" : "parameter", parameter.name, scope);
      }
    } else if (ts.isEnumMember(node)) {
      add("attribute", node.name, scope);
    } else if (ts.isAccessor(node)) {
      add("attribute", node.name, scope);
      inner = [...scope, node.name.getText(tree)];
      for (const parameter of node.parameters) add("parameter", parameter.name, inner);
    } else if (
      (ts.isFunctionDeclaration(node) ||
        ts.isMethodDeclaration(node) ||
        ts.isMethodSignature(node)) &&
      !hasModifier(node, ts.SyntaxKind.OverrideKeyword)
    ) {
      inner = addFunction(node, node.name, scope);
    } else if (ts.isPropertyDeclaration(node) || ts.isPropertySignature(node)) {
      if (!hasModifier(node, ts.SyntaxKind.OverrideKeyword)) {
        add("attribute", node.name, scope);
      }
      if (ts.isIdentifier(node.name)) inner = [...scope, node.name.text];
    } else if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name)) {
      if (isFunctionValue(node.initializer)) {
        inner = addFunction(node.initializer, node.name, scope);
      } else if (ts.isSourceFile(node.parent.parent.parent)) {
        if (CONSTANT_PATTERN.test(node.name.text)) add("constant", node.name, scope);
      }
    }
    ts.forEachChild(node, (child) => visit(child, inner));
  };
  visit(tree, []);
  return { symbols };
}

process.stdout.write(
  JSON.stringify(JSON.parse(readFileSync(0, "utf8")).map(listSymbols)),
);
