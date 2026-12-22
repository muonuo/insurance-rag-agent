import {
  ArrowLeftOutlined,
  CheckCircleOutlined,
  ClearOutlined,
  CustomerServiceOutlined,
  DeleteOutlined,
  DislikeOutlined,
  EditOutlined,
  LikeOutlined,
  MessageOutlined,
  FilePdfOutlined,
  PlusOutlined,
  SafetyCertificateOutlined,
  SendOutlined,
  ShoppingCartOutlined,
  StopOutlined,
} from '@ant-design/icons';
import { Alert, Button, Drawer, Empty, Input, Modal, Popconfirm, Spin, message as antMessage } from 'antd';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ComponentRef } from 'react';

import { attachInfoToLastAssistantMessage, normalizeAdditionalInfo } from './additionalInfo';
import {
  ApiError,
  StreamInterruptedError,
  createChatThread,
  deleteChatThread,
  getChatHistory,
  getInsurancePlan,
  listChatThreads,
  renameChatThread,
  streamChat,
  sendChatFeedback,
  clearUserProfile,
} from './api';
import { formatCategoryLabel } from './categoryLabels';
import { MarkdownMessage } from './MarkdownMessage';
import type { AdditionalInfo, AdditionalPolicy, AdditionalProduct, AuthSession, ClauseSource, PlanInterrupt, ProgressStage } from './types';
import type { ChatMessage, ChatThread } from './types';

// 固定中文进度提示：只展示后端白名单阶段，不拼接任何模型文案
const PROGRESS_LABELS: Record<ProgressStage, string> = {
  processing: '正在处理你的问题…',
  retrieval: '正在检索保险条款…',
  calculation: '正在测算保费…',
  review: '正在检查回答…',
};

interface AdvisorPageProps {
  session: AuthSession;
  onBack: () => void;
  onSessionExpired: () => void;
  onApplyProduct: (target: ApplyProductTarget) => void;
}

interface ApplyProductTarget {
  productId: string;
  planId: string;
  itemId: string;
}

export function AdvisorPage({ session, onBack, onSessionExpired, onApplyProduct }: AdvisorPageProps) {
  const [threads, setThreads] = useState<ChatThread[]>([]);
  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [loadingThreads, setLoadingThreads] = useState(true);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [pendingInterrupt, setPendingInterrupt] = useState<PlanInterrupt | null>(null);
  const [renamingThread, setRenamingThread] = useState<ChatThread | null>(null);
  const [renameTitle, setRenameTitle] = useState('');
  const [rejectReasonOpen, setRejectReasonOpen] = useState(false);
  const [rejectReason, setRejectReason] = useState('');
  const [selectedSource, setSelectedSource] = useState<SelectedSource | null>(null);
  const [planItemStatuses, setPlanItemStatuses] = useState<Record<string, ProductPlanStatus>>({});
  // 临时进度状态：只在发送期间展示，不写入messages或历史
  const [progressStage, setProgressStage] = useState<ProgressStage | null>(null);
  const activeThreadIdRef = useRef<string | null>(null);
  // 当前 SSE 流的取消控制与请求序号：切换会话/新建会话时中止旧流并让迟到回调失效
  const streamAbortRef = useRef<AbortController | null>(null);
  const requestSeqRef = useRef(0);
  // 历史加载的取消控制与序号：防止旧会话的历史响应覆盖当前会话
  const historyAbortRef = useRef<AbortController | null>(null);
  const historySeqRef = useRef(0);
  // 历史加载中禁止发送（ref 同步生效，避免 loading 状态尚未重渲染时的竞态）
  const loadingMessagesRef = useRef(false);
  // 本地消息版本：加载历史期间若已有新消息写入，迟到的历史响应不再覆盖消息列表
  const localMessageEpochRef = useRef(0);
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<ComponentRef<typeof Input.TextArea>>(null);
  const wasSendingRef = useRef(false);
  // 发送结束后把焦点还给输入框：发送期间输入框disabled会让浏览器丢掉焦点，
  // 点发送按钮时焦点也会跑到按钮上，不主动聚焦用户就得重新点一次输入框
  useEffect(() => {
    if (wasSendingRef.current && !sending) {
      inputRef.current?.focus();
    }
    wasSendingRef.current = sending;
  }, [sending]);

  // 进度回调发生在异步流里，用 ref 读取当前会话，防止旧流把新会话的进度重新点亮
  useEffect(() => {
    activeThreadIdRef.current = activeThreadId;
  }, [activeThreadId]);

  // 组件卸载时中止所有未完成的流与历史请求，避免卸载后继续 setState
  useEffect(() => () => {
    requestSeqRef.current += 1;
    streamAbortRef.current?.abort();
    streamAbortRef.current = null;
    historySeqRef.current += 1;
    historyAbortRef.current?.abort();
    historyAbortRef.current = null;
    loadingMessagesRef.current = false;
  }, []);

  const cancelActiveStream = useCallback(() => {
    requestSeqRef.current += 1;
    const controller = streamAbortRef.current;
    streamAbortRef.current = null;
    controller?.abort();
    setSending(false);
    setProgressStage(null);
  }, []);

  const cancelHistoryLoad = useCallback(() => {
    historySeqRef.current += 1;
    const controller = historyAbortRef.current;
    historyAbortRef.current = null;
    controller?.abort();
    loadingMessagesRef.current = false;
    setLoadingMessages(false);
  }, []);

  const beginStream = useCallback(() => {
    streamAbortRef.current?.abort();
    const controller = new AbortController();
    streamAbortRef.current = controller;
    const seq = ++requestSeqRef.current;
    return { seq, controller };
  }, []);

  // 判断一次流请求是否仍是当前会话的当前请求：旧会话或已被取消的回调一律忽略
  const isCurrentStream = (stream: { seq: number; controller: AbortController; threadId: string }) =>
    stream.seq === requestSeqRef.current &&
    activeThreadIdRef.current === stream.threadId &&
    !stream.controller.signal.aborted;

  const planIdsKey = useMemo(
    () => collectPlanIds(messages, pendingInterrupt).join('|'),
    [messages, pendingInterrupt],
  );

  const loadMessages = useCallback(async (threadId: string) => {
    historySeqRef.current += 1;
    const seq = historySeqRef.current;
    historyAbortRef.current?.abort();
    const controller = new AbortController();
    historyAbortRef.current = controller;
    const epoch = localMessageEpochRef.current;
    const isActiveLoad = () =>
      seq === historySeqRef.current &&
      activeThreadIdRef.current === threadId &&
      !controller.signal.aborted;
    // 历史响应只在加载期间没有任何新消息写入时才允许替换消息列表
    const isApplicable = () => isActiveLoad() && localMessageEpochRef.current === epoch;
    loadingMessagesRef.current = true;
    setLoadingMessages(true);
    setError(null);
    try {
      const history = await getChatHistory(session, threadId, controller.signal);
      if (!isApplicable()) return;
      setMessages(normalizeHistoryMessages(history.messages));
      setPendingInterrupt(history.interrupt);
    } catch (reason) {
      if (!isApplicable() || isAbortError(reason)) return;
      if (isUnauthorized(reason)) {
        onSessionExpired();
        return;
      }
      setError(reason instanceof Error ? reason.message : '会话历史加载失败');
    } finally {
      if (historyAbortRef.current === controller) {
        historyAbortRef.current = null;
      }
      if (isActiveLoad()) {
        loadingMessagesRef.current = false;
        setLoadingMessages(false);
      }
    }
  }, [onSessionExpired, session]);

  const openThread = useCallback(async (threadId: string) => {
    if (activeThreadIdRef.current === threadId) return;
    cancelActiveStream();
    setActiveThreadId(threadId);
    activeThreadIdRef.current = threadId;
    setProgressStage(null);
    setMessages([]);
    setPendingInterrupt(null);
    await loadMessages(threadId);
  }, [cancelActiveStream, loadMessages]);

  const createThread = useCallback(async () => {
    const thread = await createChatThread(session);
    setThreads((current) => [thread, ...current]);
    return thread;
  }, [session]);

  // 用户反馈：AI消息id → 已提交的评价（提交后按钮锁定）
  const [feedbackSent, setFeedbackSent] = useState<Record<string, 'up' | 'down'>>({});

  // meta事件下发本轮AI消息id，挂到最后一条assistant消息上，反馈时用于定位
  const attachMessageId = useCallback((meta: { message_id?: string }) => {
    if (!meta.message_id) return;
    setMessages((current) => {
      const last = current[current.length - 1];
      if (last?.role === 'assistant' && !last.id) {
        return [...current.slice(0, -1), { ...last, id: meta.message_id }];
      }
      return current;
    });
  }, []);

  async function submitFeedback(messageId: string, rating: 'up' | 'down') {
    if (!activeThreadId || feedbackSent[messageId]) return;
    try {
      await sendChatFeedback(session, activeThreadId, messageId, rating);
      setFeedbackSent((current) => ({ ...current, [messageId]: rating }));
      antMessage.success('感谢你的反馈');
    } catch (reason) {
      if (isUnauthorized(reason)) {
        onSessionExpired();
        return;
      }
      antMessage.error(reason instanceof Error ? reason.message : '反馈提交失败');
    }
  }

  async function clearMemory() {
    try {
      await clearUserProfile(session);
      antMessage.success('已清除记忆，后续对话将重新了解你的情况');
    } catch (reason) {
      if (isUnauthorized(reason)) {
        onSessionExpired();
        return;
      }
      antMessage.error(reason instanceof Error ? reason.message : '清除记忆失败');
    }
  }

  async function startNewThread() {
    setError(null);
    try {
      const thread = await createThread();
      cancelActiveStream();
      cancelHistoryLoad();
      setActiveThreadId(thread.id);
      activeThreadIdRef.current = thread.id;
      setProgressStage(null);
      setMessages([]);
      setPendingInterrupt(null);
    } catch (reason) {
      if (isUnauthorized(reason)) {
        onSessionExpired();
        return;
      }
      setError(reason instanceof Error ? reason.message : '新建会话失败');
    }
  }

  async function renameThread() {
    if (!renamingThread) return;
    const title = renameTitle.trim();
    if (!title) return;
    setError(null);
    try {
      const updated = await renameChatThread(session, renamingThread.id, title);
      setThreads((current) =>
        current.map((thread) => (thread.id === updated.id ? updated : thread)),
      );
      setRenamingThread(null);
      setRenameTitle('');
    } catch (reason) {
      if (isUnauthorized(reason)) {
        onSessionExpired();
        return;
      }
      setError(reason instanceof Error ? reason.message : '重命名会话失败');
    }
  }

  async function deleteThread(threadId: string) {
    setError(null);
    try {
      await deleteChatThread(session, threadId);
      const nextThreads = threads.filter((thread) => thread.id !== threadId);
      setThreads(nextThreads);
      if (activeThreadId === threadId) {
        const nextActive = nextThreads[0];
        cancelActiveStream();
        cancelHistoryLoad();
        setActiveThreadId(nextActive?.id ?? null);
        activeThreadIdRef.current = nextActive?.id ?? null;
        setProgressStage(null);
        setMessages([]);
        setPendingInterrupt(null);
        if (nextActive) await loadMessages(nextActive.id);
      }
    } catch (reason) {
      if (isUnauthorized(reason)) {
        onSessionExpired();
        return;
      }
      setError(reason instanceof Error ? reason.message : '删除会话失败');
    }
  }

  useEffect(() => {
    let ignore = false;
    async function loadThreads() {
      setLoadingThreads(true);
      setError(null);
      try {
        const loaded = await listChatThreads(session);
        if (ignore) return;
        if (loaded.length === 0) {
          const thread = await createChatThread(session);
          if (ignore) return;
          setThreads([thread]);
          setActiveThreadId(thread.id);
          activeThreadIdRef.current = thread.id;
          setProgressStage(null);
          setMessages([]);
          setPendingInterrupt(null);
          return;
        }
        setThreads(loaded);
        setActiveThreadId(loaded[0].id);
        activeThreadIdRef.current = loaded[0].id;
        setProgressStage(null);
        await loadMessages(loaded[0].id);
      } catch (reason) {
        if (!ignore) {
          if (isUnauthorized(reason)) {
            onSessionExpired();
            return;
          }
          setError(reason instanceof Error ? reason.message : '会话加载失败');
        }
      } finally {
        if (!ignore) setLoadingThreads(false);
      }
    }
    void loadThreads();
    return () => {
      ignore = true;
    };
  }, [loadMessages, onSessionExpired, session]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [messages, sending]);

  useEffect(() => {
    const planIds = planIdsKey ? planIdsKey.split('|') : [];
    if (planIds.length === 0) {
      setPlanItemStatuses({});
      return;
    }

    let ignore = false;
    async function refreshPlanItemStatuses() {
      try {
        const plans = await Promise.all(planIds.map((planId) => getInsurancePlan(session, planId)));
        if (!ignore) setPlanItemStatuses(mergePlanItemStatuses(plans));
      } catch (reason) {
        if (ignore) return;
        if (isUnauthorized(reason)) {
          onSessionExpired();
        }
      }
    }

    void refreshPlanItemStatuses();
    return () => {
      ignore = true;
    };
  }, [onSessionExpired, planIdsKey, session]);

  async function sendMessage() {
    const content = input.trim();
    if (!content || sending || loadingThreads || loadingMessagesRef.current) return;
    setInput('');
    setSending(true);
    setError(null);
    setPendingInterrupt(null);
    setProgressStage(null);
    const startSeq = requestSeqRef.current;
    let stream: { seq: number; controller: AbortController; threadId: string } | null = null;
    try {
      let threadId = activeThreadId;
      if (!threadId) {
        const thread = await createThread();
        threadId = thread.id;
        setActiveThreadId(threadId);
        activeThreadIdRef.current = threadId;
        setMessages([]);
        setPendingInterrupt(null);
      }
      stream = { ...beginStream(), threadId };
      const { controller } = stream;
      const isCurrent = () => isCurrentStream(stream!);
      localMessageEpochRef.current += 1;
      setMessages((current) => [
        ...current,
        { role: 'user', content },
        { role: 'assistant', content: '' },
      ]);
      await streamChat(session, threadId, { message: content }, {
        onMessage: (chunk) => {
          // 正文到达立即清进度；只接受当前会话的当前请求
          if (!isCurrent()) return;
          setProgressStage(null);
          appendAssistantChunk(chunk);
        },
        onMeta: (meta) => {
          if (isCurrent()) attachMessageId(meta);
        },
        onAdditionalInfo: (info) => {
          if (isCurrent()) appendAdditionalInfo(info);
        },
        onProgress: (stage) => {
          if (isCurrent()) setProgressStage(stage);
        },
        onInterrupt: (interrupt) => {
          if (!isCurrent()) return;
          setProgressStage(null);
          setPendingInterrupt(interrupt);
          removeEmptyAssistantMessage();
        },
      }, { signal: controller.signal });
      if (isCurrent()) {
        setThreads((current) =>
          current.map((thread) =>
            thread.id === threadId
              ? { ...thread, title: thread.title === '保险咨询' ? content.slice(0, 20) : thread.title }
              : thread,
          ),
        );
      }
    } catch (reason) {
      if (stream) {
        if (!isCurrentStream(stream)) return;
      } else if (requestSeqRef.current !== startSeq) {
        return;
      }
      if (isUnauthorized(reason)) {
        onSessionExpired();
        return;
      }
      const failureMessage = reason instanceof Error ? reason.message : '消息发送失败';
      removeEmptyAssistantMessage();
      if (stream && reason instanceof StreamInterruptedError) {
        // 收到 done 前断流：重新拉取该会话历史与待确认状态，避免停留在半截回答；
        // loadMessages 会清空 error，恢复后再提示本次断流
        await loadMessages(stream.threadId);
        if (isCurrentStream(stream)) setError(failureMessage);
      } else {
        setError(failureMessage);
      }
    } finally {
      if (stream) {
        if (streamAbortRef.current === stream.controller) {
          streamAbortRef.current = null;
        }
        if (isCurrentStream(stream)) {
          setSending(false);
          setProgressStage(null);
        }
      } else if (requestSeqRef.current === startSeq) {
        setSending(false);
        setProgressStage(null);
      }
    }
  }

  async function submitDecision(action: 'approve' | 'reject', reason?: string) {
    if (!activeThreadId || sending || loadingThreads || loadingMessagesRef.current) return;
    const decision =
      action === 'approve'
        ? { action: 'approve' }
        : { action: 'reject', reject_reason: reason?.trim() || '用户未填写原因' };
    setPendingInterrupt(null);
    setSending(true);
    setError(null);
    setProgressStage(null);
    const threadId = activeThreadId;
    const stream = { ...beginStream(), threadId };
    const { controller } = stream;
    const isCurrent = () => isCurrentStream(stream);
    localMessageEpochRef.current += 1;
    setMessages((current) => [
      ...current,
      {
        role: 'user',
        content: action === 'approve' ? '确认保存保险方案' : '取消保存保险方案',
      },
      { role: 'assistant', content: '' },
    ]);
    try {
      await streamChat(session, threadId, { decision }, {
        onMessage: (chunk) => {
          if (!isCurrent()) return;
          setProgressStage(null);
          appendAssistantChunk(chunk);
        },
        onMeta: (meta) => {
          if (isCurrent()) attachMessageId(meta);
        },
        onAdditionalInfo: (info) => {
          if (isCurrent()) appendAdditionalInfo(info);
        },
        onProgress: (stage) => {
          if (isCurrent()) setProgressStage(stage);
        },
        onInterrupt: (interrupt) => {
          if (!isCurrent()) return;
          setProgressStage(null);
          setPendingInterrupt(interrupt);
          removeEmptyAssistantMessage();
        },
      }, { signal: controller.signal });
    } catch (reason) {
      if (!isCurrent()) return;
      if (isUnauthorized(reason)) {
        onSessionExpired();
        return;
      }
      const failureMessage = reason instanceof Error ? reason.message : '操作提交失败';
      removeEmptyAssistantMessage();
      if (reason instanceof StreamInterruptedError) {
        // 提前断流：重新拉取历史与待确认状态（保存结果以服务端为准）；
        // loadMessages 会清空 error，恢复后再提示本次断流
        await loadMessages(threadId);
        if (isCurrent()) setError(failureMessage);
      } else {
        setError(failureMessage);
      }
    } finally {
      if (streamAbortRef.current === controller) {
        streamAbortRef.current = null;
      }
      if (isCurrent()) {
        setSending(false);
        setProgressStage(null);
      }
    }
  }

  function appendAssistantChunk(chunk: string) {
    setMessages((current) => {
      const next = [...current];
      const last = next[next.length - 1];
      if (last?.role === 'assistant') {
        next[next.length - 1] = { ...last, content: last.content + chunk };
      }
      return next;
    });
  }

  function appendAdditionalInfo(raw: unknown) {
    const info = normalizeAdditionalInfo(raw);
    setMessages((current) => attachInfoToLastAssistantMessage(current, info));
  }

  function removeEmptyAssistantMessage() {
    setMessages((current) => {
      const last = current[current.length - 1];
      if (last?.role === 'assistant' && last.content === '') {
        return current.slice(0, -1);
      }
      return current;
    });
  }

  return (
    <div className="advisor-page">
      <header className="advisor-header">
        <div className="brand">
          <span className="brand__mark"><SafetyCertificateOutlined /></span>
          <span><strong>安心保</strong><small>智能顾问</small></span>
        </div>
        <div>
          <span>{session.user.displayName || session.user.username}</span>
          <Popconfirm
            title="清除记忆"
            description="将清空AI记住的年龄、家庭、预算等信息，会话历史不受影响。"
            okText="清除"
            cancelText="取消"
            onConfirm={() => void clearMemory()}
          >
            <Button icon={<ClearOutlined />}>清除记忆</Button>
          </Popconfirm>
          <Button icon={<ArrowLeftOutlined />} onClick={onBack}>返回商城</Button>
        </div>
      </header>
      <main className="advisor-workspace">
        <aside className="thread-panel">
          <Button block type="primary" icon={<PlusOutlined />} onClick={() => void startNewThread()}>
            新建咨询
          </Button>
          <div className="thread-list">
            {loadingThreads ? <Spin /> : null}
            {!loadingThreads && threads.length === 0 ? <Empty description="暂无会话" /> : null}
            {threads.map((thread) => (
              <div
                className={thread.id === activeThreadId ? 'thread-item is-active' : 'thread-item'}
                key={thread.id}
              >
                <button type="button" onClick={() => void openThread(thread.id)}>
                  <MessageOutlined />
                  <span className="thread-text">
                    <strong>{thread.title}</strong>
                    <small>{formatThreadTime(thread.created_at)}</small>
                  </span>
                </button>
                <div className="thread-actions">
                  <Button
                    type="text"
                    size="small"
                    icon={<EditOutlined />}
                    onClick={() => {
                      setRenamingThread(thread);
                      setRenameTitle(thread.title);
                    }}
                  />
                  <Popconfirm
                    title="删除会话"
                    description="删除后会同时清理该会话的历史状态。"
                    okText="删除"
                    cancelText="取消"
                    onConfirm={() => void deleteThread(thread.id)}
                  >
                    <Button type="text" danger size="small" icon={<DeleteOutlined />} />
                  </Popconfirm>
                </div>
              </div>
            ))}
          </div>
        </aside>

        <section className="chat-panel">
          {error ? <Alert className="chat-alert" type="error" showIcon message={error} /> : null}
          <div className="chat-scroll">
            {loadingMessages ? (
              <div className="chat-loading"><Spin /></div>
            ) : messages.length === 0 ? (
              <div className="chat-empty">
                <CustomerServiceOutlined />
                <h1>你好，我是安心保智能顾问</h1>
                <p>告诉我你的年龄、职业、预算和关注的保障类型，我会协助你梳理保险方案。</p>
              </div>
            ) : (
              messages.map((message, index) => (
                <div className={`chat-message chat-message--${message.role}`} key={`${message.role}-${index}`}>
                  <div>
                    {message.content ? (
                      <MessageContent
                        message={message}
                        onApplyProduct={onApplyProduct}
                        planItemStatuses={planItemStatuses}
                        onSourceClick={(source, answerContent) =>
                          setSelectedSource({ source, answerContent })
                        }
                      />
                    ) : sending && progressStage ? (
                      PROGRESS_LABELS[progressStage]
                    ) : (
                      '正在整理回复...'
                    )}
                  </div>
                  {message.role === 'assistant' && message.id && message.content ? (
                    <div className="chat-feedback">
                      <Button
                        size="small"
                        type={feedbackSent[message.id!] === 'up' ? 'primary' : 'text'}
                        icon={<LikeOutlined />}
                        disabled={!!feedbackSent[message.id!]}
                        onClick={() => void submitFeedback(message.id!, 'up')}
                      />
                      <Button
                        size="small"
                        type={feedbackSent[message.id!] === 'down' ? 'primary' : 'text'}
                        icon={<DislikeOutlined />}
                        disabled={!!feedbackSent[message.id!]}
                        onClick={() => void submitFeedback(message.id!, 'down')}
                      />
                    </div>
                  ) : null}
                </div>
              ))
            )}
            {pendingInterrupt ? (
              <PlanInterruptCard
                interrupt={pendingInterrupt}
                loading={sending}
                onApprove={() => void submitDecision('approve')}
                onReject={() => {
                  setRejectReason('');
                  setRejectReasonOpen(true);
                }}
                onApplyProduct={onApplyProduct}
                planItemStatuses={planItemStatuses}
              />
            ) : null}
            <div ref={bottomRef} />
          </div>
          <div className="chat-composer">
            <Input.TextArea
              ref={inputRef}
              value={input}
              autoSize={{ minRows: 1, maxRows: 4 }}
              placeholder="描述你的保险需求，例如：30岁，有医保，预算每年3000元，想配置医疗险和重疾险"
              disabled={sending || loadingThreads || loadingMessages}
              onChange={(event) => setInput(event.target.value)}
              onPressEnter={(event) => {
                if (!event.shiftKey) {
                  event.preventDefault();
                  void sendMessage();
                }
              }}
            />
            <Button
              type="primary"
              icon={<SendOutlined />}
              loading={sending}
              disabled={loadingThreads || loadingMessages}
              onClick={() => void sendMessage()}
            >
              发送
            </Button>
          </div>
        </section>
      </main>
      <Modal
        open={renamingThread !== null}
        title="重命名会话"
        okText="保存"
        cancelText="取消"
        onOk={() => void renameThread()}
        onCancel={() => {
          setRenamingThread(null);
          setRenameTitle('');
        }}
      >
        <Input
          value={renameTitle}
          maxLength={80}
          placeholder="请输入会话名称"
          onChange={(event) => setRenameTitle(event.target.value)}
          onPressEnter={() => void renameThread()}
        />
      </Modal>
      <Modal
        open={rejectReasonOpen}
        title="取消保存方案"
        okText="提交"
        cancelText="返回"
        okButtonProps={{ disabled: !rejectReason.trim() }}
        onOk={() => {
          setRejectReasonOpen(false);
          void submitDecision('reject', rejectReason);
        }}
        onCancel={() => setRejectReasonOpen(false)}
      >
        <Input.TextArea
          value={rejectReason}
          autoSize={{ minRows: 3, maxRows: 5 }}
          maxLength={200}
          showCount
          placeholder="请填写取消原因，例如：费用太高了，我想换一个预算更低的方案"
          onChange={(event) => setRejectReason(event.target.value)}
        />
      </Modal>
      <Drawer
        open={selectedSource !== null}
        title="条款引用"
        width={680}
        onClose={() => setSelectedSource(null)}
      >
        {selectedSource ? (
          <ClauseSourceDetail
            answerContent={selectedSource.answerContent}
            source={selectedSource.source}
          />
        ) : null}
      </Drawer>
    </div>
  );
}

interface PlanInterruptCardProps {
  interrupt: PlanInterrupt;
  loading: boolean;
  onApprove: () => void;
  onReject: () => void;
  onApplyProduct: (target: ApplyProductTarget) => void;
  planItemStatuses: Record<string, ProductPlanStatus>;
}

function MessageContent({
  message,
  onApplyProduct,
  planItemStatuses,
  onSourceClick,
}: {
  message: ChatMessage;
  onApplyProduct: (target: ApplyProductTarget) => void;
  planItemStatuses: Record<string, ProductPlanStatus>;
  onSourceClick: (source: ClauseSource, answerContent: string) => void;
}) {
  const sources = extractClauseSources(message.additionalInfo);
  const sourceRefs = buildSourceRefs(message.content, sources);
  const sourceById = new Map(sources.map((source) => [source.source_id, source]));
  return (
    <>
      <MarkdownMessage
        content={message.content}
        sourceRefs={sourceRefs.map((item) => ({ sourceId: item.source.source_id, number: item.number }))}
        onSourceClick={(sourceId) => {
          const source = sourceById.get(sourceId);
          if (source) onSourceClick(source, message.content);
        }}
      />
      {sourceRefs.length ? (
        <div className="source-list">
          <strong>引用来源</strong>
          {sourceRefs.map((item) => (
            <button
              key={item.source.source_id}
              type="button"
              onClick={() => onSourceClick(item.source, message.content)}
            >
              <span>[{item.number}]</span>
              <FilePdfOutlined />
              <span>{sourceReferenceLabel(item.source)}</span>
            </button>
          ))}
        </div>
      ) : null}
      <ProductInfoPanel
        info={message.additionalInfo}
        onApplyProduct={onApplyProduct}
        planItemStatuses={planItemStatuses}
      />
      <PolicyInfoPanel info={message.additionalInfo} />
    </>
  );
}

function extractClauseSources(info: AdditionalInfo[] | undefined): ClauseSource[] {
  return (info ?? [])
    .filter((item): item is Extract<AdditionalInfo, { type: 'clause_sources' }> =>
      item.type === 'clause_sources',
    )
    .flatMap((item) => item.sources);
}

function buildSourceRefs(content: string, sources: ClauseSource[]) {
  return sources
    .map((source) => {
      const index = findSourceIndex(content, source.source_id);
      return index >= 0 ? { source, index } : null;
    })
    .filter((item): item is { source: ClauseSource; index: number } => item !== null)
    .sort((left, right) => left.index - right.index)
    .map((item, index) => ({ ...item, number: index + 1 }));
}

function findSourceIndex(content: string, sourceId: string): number {
  const pattern = new RegExp(`\\[?${escapeRegExp(sourceId)}\\]?`);
  return content.search(pattern);
}

function ProductInfoPanel({
  info,
  onApplyProduct,
  planItemStatuses,
}: {
  info: AdditionalInfo[] | undefined;
  onApplyProduct: (target: ApplyProductTarget) => void;
  planItemStatuses: Record<string, ProductPlanStatus>;
}) {
  const groups = (info ?? []).filter((item): item is Extract<AdditionalInfo, { type: 'products' }> =>
    item.type === 'products',
  );
  if (groups.length === 0) return null;
  return (
    <div className="additional-products">
      {groups.map((group, groupIndex) => (
        <section key={`${group.title}-${groupIndex}`}>
          <h4>{group.title}</h4>
          <div className="additional-product-grid">
            {group.products.map((product, index) => (
              <ProductInfoCard
                product={product}
                key={textOf(product.product_id ?? product.id ?? index)}
                onApplyProduct={onApplyProduct}
                planItemStatuses={planItemStatuses}
              />
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}

function ProductInfoCard({
  product,
  onApplyProduct,
  planItemStatuses,
}: {
  product: AdditionalProduct;
  onApplyProduct: (target: ApplyProductTarget) => void;
  planItemStatuses: Record<string, ProductPlanStatus>;
}) {
  const name = textOf(product.name ?? product.product_name ?? '保险产品');
  const premium = product.annual_premium_budget ?? product.min_premium;
  const reason = product.recommendation_reason ?? product.reason;
  const status = productPlanStatus(product.status);
  const productId = productIdOf(product);
  const planId = textOf(product.plan_id).trim() || null;
  const itemId = textOf(product.id).trim() || null;
  const showApplyStatus = hasOwn(product, 'status') && hasOwn(product, 'plan_id') && status !== null;
  const displayStatus = showApplyStatus
    ? itemId ? planItemStatuses[itemId] ?? status : status
    : null;
  return (
    <article className="additional-product-card">
      <ProductInfoImage
        imageUrl={product.image_url}
        name={name}
        category={product.category}
      />
      <div className="additional-product-card__body">
      <div className="additional-product-card__title">
        <strong>{name}</strong>
        {product.category ? <span>{formatCategoryLabel(product.category)}</span> : null}
      </div>
      {product.description ? <p>{textOf(product.description)}</p> : null}
      {reason ? <p>{textOf(reason)}</p> : null}
      {Array.isArray(product.highlights) && product.highlights.length ? (
        <ul>
          {product.highlights.slice(0, 3).map((highlight) => (
            <li key={highlight}>{highlight}</li>
          ))}
        </ul>
      ) : null}
      {premium ? <small>预算参考：¥{textOf(premium)} / 年</small> : null}
        {displayStatus ? (
          <ProductStatusAction
            productId={productId}
            planId={planId}
            itemId={itemId}
            status={displayStatus}
            onApplyProduct={onApplyProduct}
          />
      ) : null}
      </div>
    </article>
  );
}

function ProductInfoImage({
  imageUrl,
  name,
  category,
}: {
  imageUrl?: string | null;
  name: string;
  category?: string;
}) {
  const [imageFailed, setImageFailed] = useState(false);
  const fallback = category ? formatCategoryLabel(category) : name.slice(0, 4);
  return (
    <div className="additional-product-card__image">
      {imageUrl && !imageFailed ? (
        <img
          src={imageUrl}
          alt={name}
          loading="lazy"
          referrerPolicy="no-referrer"
          onError={() => setImageFailed(true)}
        />
      ) : (
        <span>{fallback}</span>
      )}
    </div>
  );
}

function PolicyInfoPanel({ info }: { info: AdditionalInfo[] | undefined }) {
  const groups = (info ?? []).filter((item): item is Extract<AdditionalInfo, { type: 'policies' }> =>
    item.type === 'policies',
  );
  if (groups.length === 0) return null;
  return (
    <div className="additional-policies">
      {groups.map((group, groupIndex) => (
        <section key={`${group.title}-${groupIndex}`}>
          <h4>{group.title}</h4>
          <div className="policy-card-grid">
            {group.policies.map((policy, index) => (
              <PolicyInfoCard policy={policy} key={textOf(policy.id ?? policy.policy_number ?? index)} />
            ))}
          </div>
        </section>
      ))}
    </div>
  );
}

function PolicyInfoCard({ policy }: { policy: AdditionalPolicy }) {
  const productName = textOf(policy.product?.name ?? policy.policy_snapshot?.product_name ?? '保险产品');
  const category = textOf(policy.product?.category ?? policy.policy_snapshot?.category);
  const coverageAmount = policy.coverage_amount ?? policy.coverage_snapshot?.coverage_amount ?? policy.coverage_snapshot?.annual_limit;
  return (
    <article className="policy-card">
      <div className="policy-card__top">
        <div>
          <strong>{productName}</strong>
          {policy.policy_number ? <span>{textOf(policy.policy_number)}</span> : null}
        </div>
        <em className={`policy-status policy-status--${textOf(policy.status || 'active')}`}>
          {formatPolicyStatus(policy.status)}
        </em>
      </div>
      <dl>
        {category ? <PolicyField label="险种" value={formatCategoryLabel(category)} /> : null}
        <PolicyField label="被保人" value={textOf(policy.insured_name || '未提供')} />
        {policy.insured_phone ? <PolicyField label="联系电话" value={textOf(policy.insured_phone)} /> : null}
        <PolicyField label="保障期间" value={policyPeriod(policy)} />
        {coverageAmount ? <PolicyField label="保额/限额" value={`¥${formatMoney(coverageAmount)}`} /> : null}
        {policy.premium_amount ? <PolicyField label="保费" value={`¥${formatMoney(policy.premium_amount)} / 年`} /> : null}
      </dl>
    </article>
  );
}

function PolicyField({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

function policyPeriod(policy: AdditionalPolicy): string {
  const start = formatDate(policy.effective_at);
  const end = formatDate(policy.expires_at);
  if (start && end) return `${start} 至 ${end}`;
  return start || end || '未提供';
}

function formatDate(value: unknown): string {
  const text = textOf(value);
  return text ? text.slice(0, 10) : '';
}

function formatMoney(value: unknown): string {
  const amount = Number(value);
  return Number.isFinite(amount) ? amount.toLocaleString('zh-CN') : textOf(value);
}

function formatPolicyStatus(value: unknown): string {
  switch (textOf(value)) {
    case 'active':
      return '生效中';
    case 'pending':
      return '待生效';
    case 'expired':
      return '已失效';
    case 'terminated':
      return '已终止';
    default:
      return textOf(value || '未知');
  }
}

interface SelectedSource {
  source: ClauseSource;
  answerContent: string;
}

function ClauseSourceDetail({
  source,
  answerContent,
}: {
  source: ClauseSource;
  answerContent: string;
}) {
  const highlightedBlocks = buildHighlightedBlocks(answerContent, source);
  return (
    <div className="clause-source-detail">
      <div className="clause-source-header">
        <FilePdfOutlined />
        <div>
          <h3>{documentName(source)}</h3>
          <dl>
            {source.clause_no ? (
              <div>
                <dt>注册号</dt>
                <dd>{source.clause_no}</dd>
              </div>
            ) : null}
            {source.section_path ? (
              <div>
                <dt>章节</dt>
                <dd>
                  <SectionPath value={source.section_path} />
                </dd>
              </div>
            ) : null}
          </dl>
        </div>
      </div>
      {source.content ? (
        <div className="clause-source-content">
          <MarkdownMessage
            content={source.content}
            shouldHighlightBlock={(text) => highlightedBlocks.has(normalizeText(text))}
          />
        </div>
      ) : null}
    </div>
  );
}

function SectionPath({ value }: { value: unknown }) {
  const parts = sectionPathParts(value);
  if (parts.length === 0) return null;
  return (
    <div className="section-path">
      {parts.map((part, index) => (
        <span key={`${part}-${index}`}>{part}</span>
      ))}
    </div>
  );
}

function sourceReferenceLabel(source: ClauseSource): string {
  const registration = source.clause_no ? ` 注册号：${source.clause_no}` : '';
  return `${documentName(source)}${registration}`;
}

function documentName(source: ClauseSource): string {
  return source.clause_name || source.document_name || source.source_id;
}

function sectionPathParts(value: unknown): string[] {
  if (Array.isArray(value)) {
    return value.map((item) => textOf(item).trim()).filter(Boolean);
  }
  return textOf(value)
    .split(/\s*[>/／|]\s*|\s{2,}/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function buildHighlightedBlocks(answerContent: string, source: ClauseSource): Set<string> {
  const referenceSentence = findReferenceSentence(answerContent, source.source_id);
  const content = source.content ?? '';
  if (!referenceSentence || !content) return new Set();

  const paragraphs = content
    .split(/\n{2,}/)
    .map((item) => item.trim())
    .filter((item) => item && !item.startsWith('#'));
  const scored = paragraphs
    .map((paragraph) => ({
      paragraph,
      score: textSimilarity(referenceSentence, paragraph),
    }))
    .filter((item) => item.score >= 0.08)
    .sort((left, right) => right.score - left.score)
    .slice(0, 2);
  return new Set(scored.map((item) => normalizeText(item.paragraph)));
}

function findReferenceSentence(content: string, sourceId: string): string | null {
  const normalized = content.replace(/\n+/g, ' ');
  const pattern = new RegExp(`[^。！？.!?]*\\[?${escapeRegExp(sourceId)}\\]?[^。！？.!?]*[。！？.!?]?`);
  const match = normalized.match(pattern);
  return match?.[0]?.replace(new RegExp(`\\[?${escapeRegExp(sourceId)}\\]?`, 'g'), '').trim() || null;
}

function textSimilarity(left: string, right: string): number {
  const leftTokens = significantTokens(left);
  const rightTokens = significantTokens(right);
  if (leftTokens.size === 0 || rightTokens.size === 0) return 0;
  let overlap = 0;
  for (const token of leftTokens) {
    if (rightTokens.has(token)) overlap += 1;
  }
  return overlap / Math.sqrt(leftTokens.size * rightTokens.size);
}

function significantTokens(text: string): Set<string> {
  const normalized = normalizeText(text);
  const tokens = new Set<string>();
  for (const match of normalized.matchAll(/[\u4e00-\u9fa5]{2,}|[a-zA-Z0-9]{2,}/g)) {
    const token = match[0].toLowerCase();
    if (!STOP_WORDS.has(token)) tokens.add(token);
  }
  return tokens;
}

function normalizeText(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

const STOP_WORDS = new Set([
  '保险',
  '条款',
  '产品',
  '可以',
  '如果',
  '以及',
  '或者',
  '这个',
  '该款',
  '相关',
  '责任',
  '保障',
]);

function PlanInterruptCard({
  interrupt,
  loading,
  onApprove,
  onReject,
  onApplyProduct,
  planItemStatuses,
}: PlanInterruptCardProps) {
  const items = extractPlanItems(interrupt.plan);
  const planId = planIdOf(interrupt.plan);
  return (
    <div className="plan-interrupt">
      <div className="plan-interrupt__header">
        <div>
          <span>方案确认</span>
          <h3>{interrupt.confirm_info}</h3>
        </div>
        <SafetyCertificateOutlined />
      </div>
      <PlanSummary plan={interrupt.plan} itemCount={items.length} />
      {items.length ? (
        <div className="plan-items">
          {items.map((item, index) => {
            const status = productPlanStatus(item.status);
            const productId = productIdOf(item);
            const itemPlanId = textOf(item.plan_id).trim() || planId;
            const itemId = textOf(item.id).trim() || null;
            const displayStatus = itemId ? planItemStatuses[itemId] ?? status : status;
            return (
              <div className="plan-item" key={textOf(item.id ?? item.product_id ?? index)}>
              <div className="plan-item__top">
                <strong>{textOf(item.name ?? item.product_name ?? `产品 ${index + 1}`)}</strong>
                <span>{formatCategoryLabel(item.category ?? item.insurance_category)}</span>
              </div>
              {item.annual_premium_budget ? (
                <small>预算参考：¥{textOf(item.annual_premium_budget)} / 年</small>
              ) : null}
              {item.recommendation_reason || item.reason ? (
                <p>{textOf(item.recommendation_reason ?? item.reason)}</p>
              ) : null}
              {displayStatus ? (
                <ProductStatusAction
                  productId={productId}
                  planId={itemPlanId}
                  itemId={itemId}
                  status={displayStatus}
                  onApplyProduct={onApplyProduct}
                />
              ) : null}
              </div>
            );
          })}
        </div>
      ) : (
        <pre>{JSON.stringify(interrupt.plan, null, 2)}</pre>
      )}
      <div className="plan-actions">
        <Button
          type="primary"
          icon={<CheckCircleOutlined />}
          loading={loading}
          disabled={!interrupt.action.includes('approve')}
          onClick={onApprove}
        >
          确认保存方案
        </Button>
        <Button
          danger
          icon={<StopOutlined />}
          disabled={loading || !interrupt.action.includes('reject')}
          onClick={onReject}
        >
          继续调整
        </Button>
      </div>
    </div>
  );
}

type ProductPlanStatus = 'uninsured' | 'applying' | 'insured';

const PRODUCT_STATUS_LABELS: Record<ProductPlanStatus, string> = {
  uninsured: '未投保',
  applying: '投保中',
  insured: '已投保',
};

function productPlanStatus(value: unknown): ProductPlanStatus | null {
  const status = textOf(value).toLowerCase();
  if (status === 'uninsured' || status === 'applying' || status === 'insured') return status;
  return null;
}

function productIdOf(record: Record<string, unknown>): string | null {
  const productId = textOf(record.product_id).trim();
  return productId || null;
}

function planIdOf(plan: unknown): string | null {
  if (!plan || typeof plan !== 'object') return null;
  const planId = textOf((plan as Record<string, unknown>).id).trim();
  return planId || null;
}

function collectPlanIds(messages: ChatMessage[], interrupt: PlanInterrupt | null): string[] {
  const planIds = new Set<string>();
  messages.forEach((message) => {
    (message.additionalInfo ?? []).forEach((info) => {
      if (info.type !== 'products') return;
      info.products.forEach((product) => {
        addPlanId(planIds, product.plan_id);
      });
    });
  });
  if (interrupt) {
    addPlanId(planIds, planIdOf(interrupt.plan));
    extractPlanItems(interrupt.plan).forEach((item) => addPlanId(planIds, item.plan_id));
  }
  return Array.from(planIds).sort();
}

function mergePlanItemStatuses(plans: unknown[]): Record<string, ProductPlanStatus> {
  const statuses: Record<string, ProductPlanStatus> = {};
  plans.forEach((plan) => {
    extractPlanItems(plan).forEach((item) => {
      const itemId = textOf(item.id).trim();
      const status = productPlanStatus(item.status);
      if (itemId && status) statuses[itemId] = status;
    });
  });
  return statuses;
}

function addPlanId(target: Set<string>, value: unknown) {
  const planId = textOf(value).trim();
  if (planId) target.add(planId);
}

function ProductStatusAction({
  productId,
  planId,
  itemId,
  status,
  onApplyProduct,
}: {
  productId: string | null;
  planId: string | null;
  itemId: string | null;
  status: ProductPlanStatus;
  onApplyProduct: (target: ApplyProductTarget) => void;
}) {
  const canApply = status !== 'insured' && productId !== null && planId !== null && itemId !== null;
  return (
    <div className="product-status-row">
      <span className={`product-status product-status--${status}`}>
        {PRODUCT_STATUS_LABELS[status]}
      </span>
      {status === 'insured' ? (
        <span className="product-status-note">已完成投保</span>
      ) : (
        <Button
          size="small"
          type={status === 'uninsured' ? 'primary' : 'default'}
          icon={<ShoppingCartOutlined />}
          disabled={!canApply}
          onClick={() => {
            if (productId && planId && itemId) onApplyProduct({ productId, planId, itemId });
          }}
        >
          {status === 'uninsured' ? '去投保' : '继续投保'}
        </Button>
      )}
    </div>
  );
}

function PlanSummary({ plan, itemCount }: { plan: unknown; itemCount: number }) {
  if (!plan || typeof plan !== 'object') return null;
  const record = plan as Record<string, unknown>;
  const name = record.name ?? record.plan_name ?? record.title;
  const summary = record.summary ?? record.budget_note ?? record.recommendation_reason;
  const budget = record.annual_premium_budget;
  if (!name && !summary && !budget && itemCount === 0) return null;
  return (
    <div className="plan-summary">
      <div>
        {name ? <strong>{textOf(name)}</strong> : null}
        {summary ? <p>{textOf(summary)}</p> : null}
      </div>
      <dl>
        <div>
          <dt>产品数</dt>
          <dd>{itemCount}</dd>
        </div>
        {budget ? (
          <div>
            <dt>预算参考</dt>
            <dd>¥{textOf(budget)} / 年</dd>
          </div>
        ) : null}
      </dl>
    </div>
  );
}

function extractPlanItems(plan: unknown): Array<Record<string, unknown>> {
  if (!plan || typeof plan !== 'object') return [];
  const record = plan as Record<string, unknown>;
  const rawItems = record.items ?? record.plan_items ?? record.products;
  return Array.isArray(rawItems)
    ? rawItems.filter((item): item is Record<string, unknown> =>
        Boolean(item) && typeof item === 'object',
      )
    : [];
}

function textOf(value: unknown): string {
  if (value === null || value === undefined) return '';
  return typeof value === 'string' ? value : String(value);
}

function hasOwn(record: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(record, key);
}

function normalizeHistoryMessages(messages: ChatMessage[]): ChatMessage[] {
  return messages.map((message) => ({
    role: message.role,
    content: message.content,
    id: message.id,
    additionalInfo: normalizeAdditionalInfo(message.additional_info),
  }));
}

function isUnauthorized(reason: unknown): boolean {
  return reason instanceof ApiError && reason.status === 401;
}

function isAbortError(reason: unknown): boolean {
  return (
    (reason instanceof DOMException && reason.name === 'AbortError') ||
    (typeof reason === 'object' && reason !== null && (reason as { name?: unknown }).name === 'AbortError')
  );
}

function formatThreadTime(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  const pad = (num: number) => String(num).padStart(2, '0');
  return `${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(date.getHours())}:${pad(date.getMinutes())}`;
}

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}
