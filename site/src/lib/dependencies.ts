// Scientific dependencies declared by the existing articles.
export const dependencies: Record<string, string[]> = {
  exp022: [], exp023: [], exp024: ['exp022'], exp025: ['exp022'],
  exp047: [], exp054: [], exp080: [], exp081: [],
  exp082: ['exp022'], exp099: [],
  exp117: [], exp134: ['exp022'],
  exp180: ['exp022', 'exp054', 'exp117'],
};
export function downstream(experiment: string): string[] {
  return Object.keys(dependencies).filter(id => dependencies[id].includes(experiment)).sort();
}
