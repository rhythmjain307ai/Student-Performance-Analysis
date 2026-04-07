import React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useForm } from "react-hook-form";
import { zodResolver } from "@hookform/resolvers/zod";
import * as z from "zod";
import { motion, AnimatePresence } from "framer-motion";
import { BookOpen, GraduationCap, CheckCircle2, XCircle, ChevronRight, Activity, Clock, Award, Users, MonitorPlay, UserCircle } from "lucide-react";

import { usePredictPerformance } from "@workspace/api-client-react";
import type { PredictInputGender, PredictInputParentSupport } from "@workspace/api-client-react/src/generated/api.schemas";

import { Toaster } from "@/components/ui/toaster";
import { TooltipProvider } from "@/components/ui/tooltip";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle, CardFooter } from "@/components/ui/card";
import { Form, FormControl, FormDescription, FormField, FormItem, FormLabel, FormMessage } from "@/components/ui/form";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Progress } from "@/components/ui/progress";

const queryClient = new QueryClient();

const formSchema = z.object({
  gender: z.enum(["Male", "Female"]),
  attendance: z.number().min(70).max(95),
  studyHours: z.number().min(0).max(30),
  prevGrade: z.number().min(0).max(100),
  extraCurricular: z.number().min(0).max(3),
  parentSupport: z.enum(["Low", "Medium", "High"]),
  onlineClasses: z.boolean(),
});

type FormValues = z.infer<typeof formSchema>;

function GradePredictor() {
  const predict = usePredictPerformance();
  
  const form = useForm<FormValues>({
    resolver: zodResolver(formSchema),
    defaultValues: {
      gender: "Female",
      attendance: 85,
      studyHours: 15,
      prevGrade: 75,
      extraCurricular: 1,
      parentSupport: "Medium",
      onlineClasses: false,
    },
  });

  const onSubmit = (values: FormValues) => {
    predict.mutate({
      data: {
        gender: values.gender as PredictInputGender,
        attendance: values.attendance,
        studyHours: values.studyHours,
        prevGrade: values.prevGrade,
        extraCurricular: values.extraCurricular,
        parentSupport: values.parentSupport as PredictInputParentSupport,
        onlineClasses: values.onlineClasses,
      },
    });
  };

  const result = predict.data;

  return (
    <div className="min-h-[100dvh] bg-background w-full selection:bg-primary/20">
      <header className="border-b bg-card">
        <div className="container mx-auto px-4 h-16 flex items-center justify-between">
          <div className="flex items-center gap-2 text-primary font-semibold text-xl">
            <GraduationCap className="h-6 w-6" />
            Grade Predictor
          </div>
          <div className="text-sm text-muted-foreground font-medium">
            AI-Powered Academic Insights
          </div>
        </div>
      </header>

      <main className="container mx-auto px-4 py-8 lg:py-12 max-w-6xl">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          
          <div className="lg:col-span-7 xl:col-span-8">
            <div className="mb-8">
              <h1 className="text-3xl lg:text-4xl font-bold tracking-tight text-foreground mb-3">
                Let's predict your final grade
              </h1>
              <p className="text-lg text-muted-foreground">
                Enter your academic details below. Our model will analyze your habits and give you an accurate prediction.
              </p>
            </div>

            <Card className="shadow-sm border-border">
              <CardContent className="p-6">
                <Form {...form}>
                  <form onSubmit={form.handleSubmit(onSubmit)} className="space-y-8" data-testid="form-prediction">
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                      
                      {/* Gender */}
                      <FormField
                        control={form.control}
                        name="gender"
                        render={({ field }) => (
                          <FormItem>
                            <FormLabel className="flex items-center gap-2">
                              <UserCircle className="w-4 h-4 text-primary" />
                              Gender
                            </FormLabel>
                            <Select onValueChange={field.onChange} defaultValue={field.value}>
                              <FormControl>
                                <SelectTrigger data-testid="input-gender">
                                  <SelectValue placeholder="Select gender" />
                                </SelectTrigger>
                              </FormControl>
                              <SelectContent>
                                <SelectItem value="Male" data-testid="option-gender-male">Male</SelectItem>
                                <SelectItem value="Female" data-testid="option-gender-female">Female</SelectItem>
                              </SelectContent>
                            </Select>
                            <FormMessage />
                          </FormItem>
                        )}
                      />

                      {/* Parent Support */}
                      <FormField
                        control={form.control}
                        name="parentSupport"
                        render={({ field }) => (
                          <FormItem>
                            <FormLabel className="flex items-center gap-2">
                              <Users className="w-4 h-4 text-primary" />
                              Parental Support
                            </FormLabel>
                            <Select onValueChange={field.onChange} defaultValue={field.value}>
                              <FormControl>
                                <SelectTrigger data-testid="input-parent-support">
                                  <SelectValue placeholder="Select support level" />
                                </SelectTrigger>
                              </FormControl>
                              <SelectContent>
                                <SelectItem value="Low" data-testid="option-support-low">Low</SelectItem>
                                <SelectItem value="Medium" data-testid="option-support-medium">Medium</SelectItem>
                                <SelectItem value="High" data-testid="option-support-high">High</SelectItem>
                              </SelectContent>
                            </Select>
                            <FormMessage />
                          </FormItem>
                        )}
                      />

                      {/* Attendance */}
                      <FormField
                        control={form.control}
                        name="attendance"
                        render={({ field }) => (
                          <FormItem className="md:col-span-2 bg-muted/30 p-4 rounded-xl border border-border/50">
                            <div className="flex justify-between items-center mb-4">
                              <FormLabel className="flex items-center gap-2 text-base">
                                <Activity className="w-4 h-4 text-primary" />
                                Attendance Rate
                              </FormLabel>
                              <span className="font-mono text-primary font-semibold bg-primary/10 px-2 py-1 rounded-md">
                                {field.value}%
                              </span>
                            </div>
                            <FormControl>
                              <Slider
                                min={70}
                                max={95}
                                step={1}
                                defaultValue={[field.value]}
                                onValueChange={(vals) => field.onChange(vals[0])}
                                className="py-2"
                                data-testid="slider-attendance"
                              />
                            </FormControl>
                            <FormDescription className="pt-2">Percentage of classes attended (70-95%).</FormDescription>
                            <FormMessage />
                          </FormItem>
                        )}
                      />

                      {/* Study Hours */}
                      <FormField
                        control={form.control}
                        name="studyHours"
                        render={({ field }) => (
                          <FormItem className="bg-muted/30 p-4 rounded-xl border border-border/50">
                            <div className="flex justify-between items-center mb-4">
                              <FormLabel className="flex items-center gap-2">
                                <Clock className="w-4 h-4 text-primary" />
                                Study Hours
                              </FormLabel>
                              <span className="font-mono text-primary font-semibold bg-primary/10 px-2 py-1 rounded-md">
                                {field.value} hrs
                              </span>
                            </div>
                            <FormControl>
                              <Slider
                                min={0}
                                max={30}
                                step={1}
                                defaultValue={[field.value]}
                                onValueChange={(vals) => field.onChange(vals[0])}
                                className="py-2"
                                data-testid="slider-study-hours"
                              />
                            </FormControl>
                            <FormDescription className="pt-2">Per week outside class.</FormDescription>
                            <FormMessage />
                          </FormItem>
                        )}
                      />

                      {/* Previous Grade */}
                      <FormField
                        control={form.control}
                        name="prevGrade"
                        render={({ field }) => (
                          <FormItem className="bg-muted/30 p-4 rounded-xl border border-border/50">
                            <div className="flex justify-between items-center mb-4">
                              <FormLabel className="flex items-center gap-2">
                                <Award className="w-4 h-4 text-primary" />
                                Previous Grade
                              </FormLabel>
                              <span className="font-mono text-primary font-semibold bg-primary/10 px-2 py-1 rounded-md">
                                {field.value}
                              </span>
                            </div>
                            <FormControl>
                              <Slider
                                min={0}
                                max={100}
                                step={1}
                                defaultValue={[field.value]}
                                onValueChange={(vals) => field.onChange(vals[0])}
                                className="py-2"
                                data-testid="slider-prev-grade"
                              />
                            </FormControl>
                            <FormDescription className="pt-2">Score out of 100.</FormDescription>
                            <FormMessage />
                          </FormItem>
                        )}
                      />

                      {/* Extracurriculars */}
                      <FormField
                        control={form.control}
                        name="extraCurricular"
                        render={({ field }) => (
                          <FormItem className="bg-muted/30 p-4 rounded-xl border border-border/50">
                            <div className="flex justify-between items-center mb-4">
                              <FormLabel className="flex items-center gap-2">
                                <BookOpen className="w-4 h-4 text-primary" />
                                Extracurriculars
                              </FormLabel>
                              <span className="font-mono text-primary font-semibold bg-primary/10 px-2 py-1 rounded-md">
                                {field.value}
                              </span>
                            </div>
                            <FormControl>
                              <Slider
                                min={0}
                                max={3}
                                step={1}
                                defaultValue={[field.value]}
                                onValueChange={(vals) => field.onChange(vals[0])}
                                className="py-2"
                                data-testid="slider-extracurricular"
                              />
                            </FormControl>
                            <FormDescription className="pt-2">Number of activities.</FormDescription>
                            <FormMessage />
                          </FormItem>
                        )}
                      />

                      {/* Online Classes */}
                      <FormField
                        control={form.control}
                        name="onlineClasses"
                        render={({ field }) => (
                          <FormItem className="flex flex-row items-center justify-between rounded-xl border border-border/50 bg-muted/30 p-4 shadow-sm">
                            <div className="space-y-0.5">
                              <FormLabel className="flex items-center gap-2 text-base">
                                <MonitorPlay className="w-4 h-4 text-primary" />
                                Online Classes
                              </FormLabel>
                              <FormDescription>
                                Are you taking online courses?
                              </FormDescription>
                            </div>
                            <FormControl>
                              <Switch
                                checked={field.value}
                                onCheckedChange={field.onChange}
                                data-testid="switch-online-classes"
                              />
                            </FormControl>
                          </FormItem>
                        )}
                      />

                    </div>

                    <Button 
                      type="submit" 
                      size="lg" 
                      className="w-full text-base font-semibold h-14"
                      disabled={predict.isPending}
                      data-testid="button-submit-prediction"
                    >
                      {predict.isPending ? (
                        <span className="flex items-center gap-2">
                          <span className="h-5 w-5 rounded-full border-2 border-primary-foreground border-r-transparent animate-spin" />
                          Analyzing your profile...
                        </span>
                      ) : (
                        <span className="flex items-center gap-2">
                          Generate Prediction
                          <ChevronRight className="w-5 h-5" />
                        </span>
                      )}
                    </Button>
                  </form>
                </Form>
              </CardContent>
            </Card>
          </div>

          <div className="lg:col-span-5 xl:col-span-4 sticky top-6">
            <AnimatePresence mode="wait">
              {!result && !predict.isPending && (
                <motion.div 
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, scale: 0.95 }}
                  className="h-[400px] flex flex-col items-center justify-center text-center p-8 rounded-2xl border-2 border-dashed border-muted bg-muted/20"
                >
                  <div className="w-16 h-16 rounded-full bg-primary/10 flex items-center justify-center mb-4 text-primary">
                    <GraduationCap className="w-8 h-8" />
                  </div>
                  <h3 className="text-xl font-semibold mb-2">Ready for your results?</h3>
                  <p className="text-muted-foreground text-sm">
                    Fill out your academic profile and hit generate to see your AI-predicted grade.
                  </p>
                </motion.div>
              )}

              {predict.isPending && (
                <motion.div 
                  initial={{ opacity: 0, scale: 0.95 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0, scale: 0.95 }}
                  className="h-[400px] flex flex-col items-center justify-center text-center p-8 rounded-2xl bg-card border shadow-sm"
                >
                  <div className="w-16 h-16 rounded-full bg-primary/10 flex items-center justify-center mb-6">
                    <span className="h-8 w-8 rounded-full border-4 border-primary border-r-transparent animate-spin" />
                  </div>
                  <h3 className="text-lg font-medium text-foreground mb-1">Crunching the numbers</h3>
                  <p className="text-muted-foreground text-sm">Our AI tutor is evaluating your habits...</p>
                </motion.div>
              )}

              {result && !predict.isPending && (
                <motion.div
                  initial={{ opacity: 0, scale: 0.9, y: 20 }}
                  animate={{ opacity: 1, scale: 1, y: 0 }}
                  transition={{ type: "spring", stiffness: 300, damping: 25 }}
                >
                  <Card className="border-2 overflow-hidden shadow-xl" data-testid="card-result">
                    <div className={`h-2 w-full ${result.passed ? 'bg-emerald-500' : 'bg-destructive'}`} />
                    <CardHeader className="pb-2 text-center pt-8">
                      <CardTitle className="text-sm font-bold uppercase tracking-wider text-muted-foreground">
                        Predicted Grade
                      </CardTitle>
                      <div className="mt-4 flex items-center justify-center gap-4">
                        <div className="text-6xl font-black tracking-tighter" data-testid="text-predicted-grade">
                          {result.predictedGrade.toFixed(1)}
                        </div>
                        <div className="text-2xl font-medium text-muted-foreground">/ 100</div>
                      </div>
                    </CardHeader>
                    <CardContent className="pt-6 pb-8 px-8 space-y-8">
                      
                      <div className="flex items-center justify-between p-4 rounded-xl bg-muted/50 border">
                        <div className="flex flex-col">
                          <span className="text-sm text-muted-foreground font-medium">Letter Grade</span>
                          <span className="text-3xl font-bold" data-testid="text-letter-grade">{result.letterGrade}</span>
                        </div>
                        <div className="h-12 w-px bg-border"></div>
                        <div className="flex flex-col items-end">
                          <span className="text-sm text-muted-foreground font-medium mb-1">Verdict</span>
                          {result.passed ? (
                            <div className="flex items-center gap-1.5 text-emerald-600 font-bold bg-emerald-500/10 px-3 py-1 rounded-md" data-testid="text-verdict">
                              <CheckCircle2 className="w-5 h-5" /> PASS
                            </div>
                          ) : (
                            <div className="flex items-center gap-1.5 text-destructive font-bold bg-destructive/10 px-3 py-1 rounded-md" data-testid="text-verdict">
                              <XCircle className="w-5 h-5" /> FAIL
                            </div>
                          )}
                        </div>
                      </div>

                      <div className="space-y-2">
                        <div className="flex justify-between text-sm">
                          <span className="font-medium text-muted-foreground">Prediction Confidence</span>
                          <span className="font-mono font-medium">{Math.round(result.confidence * 100)}%</span>
                        </div>
                        <Progress value={result.confidence * 100} className="h-2" data-testid="progress-confidence" />
                      </div>

                      <div className="bg-primary/5 border border-primary/20 rounded-xl p-4">
                        <p className="text-sm font-medium text-primary leading-relaxed" data-testid="text-motivation">
                          {result.passed 
                            ? "Great job! Your current habits point to a strong finish. Keep up the attendance and study hours." 
                            : "This is just a prediction, not a destination. Try increasing your study hours and attendance to see this score improve!"}
                        </p>
                      </div>

                    </CardContent>
                  </Card>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

        </div>
      </main>
    </div>
  );
}

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <GradePredictor />
        <Toaster />
      </TooltipProvider>
    </QueryClientProvider>
  );
}

export default App;
