#include "SignalInspector.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace
{
const auto ink = juce::Colour(0xffdce7eb);
const auto muted = juce::Colour(0xffa4b5bc);
const auto panel = juce::Colour(0xff11191e);
const auto accent = juce::Colour(0xff9bd9c3);
constexpr int waveHeight = 115;

juce::Colour spectralColour(float db)
{
    const float level = std::clamp((db + 85.0f) / 85.0f, 0.0f, 1.0f);
    return panel.interpolatedWith(juce::Colour(0xff31597d), std::min(1.0f, level * 2))
                .interpolatedWith(juce::Colour(0xffffb664), level * level);
}

float frequency(int bin, double rate)
{
    return 40.0f * std::pow(static_cast<float>(std::min(20000.0, rate * .5) / 40.0),
                            bin / 95.0f);
}
}

void SignalCapture::push(const juce::AudioBuffer<float>& buffer, bool transportRunning) noexcept
{
    if (!transportRunning)
    {
        wasRunning = false;
        activeUntil.store(0, std::memory_order_relaxed);
        return;
    }
    const auto now = juce::Time::getMillisecondCounter();
    const auto blockMs = 1000.0 * buffer.getNumSamples() / std::max(1, sampleRate.load(std::memory_order_relaxed));
    // Some hosts suspend callbacks entirely while stopped.
    const auto idleMs = static_cast<std::uint32_t>(std::ceil(std::max(100.0, 3 * blockMs)));
    if (!wasRunning || now - lastBlock > idleMs)
        playbackStarts.fetch_add(1, std::memory_order_release);
    wasRunning = true;
    lastBlock = now;
    activeUntil.store(now + idleMs, std::memory_order_relaxed);
    if (buffer.getNumChannels() == 0)
        return;
    const auto* left = buffer.getReadPointer(0);
    const auto* right = buffer.getNumChannels() > 1 ? buffer.getReadPointer(1) : left;
    const auto write = fifo.write(buffer.getNumSamples());
    int source = 0;
    write.forEach([&](int index) { samples[index] = (left[source] + right[source]) * .5f; ++source; });
}

bool SignalCapture::isTransportRunning() const noexcept
{
    const auto deadline = activeUntil.load(std::memory_order_relaxed);
    return deadline != 0 && static_cast<std::int32_t>(deadline - juce::Time::getMillisecondCounter()) > 0;
}

SignalInspector::SignalInspector(SignalCapture& source) : capture(source)
{
    for (auto* component : std::initializer_list<juce::Component*>{
             &spectralContrast, &zoomIn, &zoomOut, &window,
             &cursor, &windowLabel, &timeLabel, &levelLabel})
        addAndMakeVisible(component);
    windowLabel.setText("Window", juce::dontSendNotification);
    for (auto* label : {&windowLabel, &timeLabel, &levelLabel})
        label->setColour(juce::Label::textColourId, ink);
    timeLabel.setFont(juce::FontOptions(13.0f));
    levelLabel.setFont(juce::FontOptions(13.0f));
    window.setTitle("Window size in samples or milliseconds");
    window.setEditableText(true);
    for (const int samples : {64, 128, 256, 512, 1024, 2048, 4096, 8192})
        window.addItem(juce::String(samples) + " smp", samples);
    window.onChange = [this] { applyWindowText(); };
    updateWindowControls();
    zoomIn.setTitle("Zoom in on time");
    zoomOut.setTitle("Zoom out on time");
    zoomIn.onClick = [this] { zoomBy(0.5, 0.5); };
    zoomOut.onClick = [this] { zoomBy(2.0, 0.5); };
    cursor.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
    cursor.setTitle("History position");
    cursor.setRange(0, 1, 1);
    spectralContrast.onClick = [this]
    {
        detailImage = {};
        updateWindow();
    };
    cursor.onValueChange = [this]
    {
        seekWindowEnd(static_cast<std::int64_t>(cursor.getValue()));
    };
    history.resize(static_cast<std::size_t>(rate) * 30);
    updateWindow();
    startTimerHz(30);
}

void SignalInspector::applyWindowText()
{
    const auto text = window.getText().trim().toLowerCase();
    const auto* start = text.toRawUTF8();
    char* end = nullptr;
    auto value = std::strtod(start, &end);
    const auto unit = juce::String::fromUTF8(end).trim();
    if (end == start || !std::isfinite(value))
    {
        updateWindowControls();
        return;
    }
    if (unit == "ms")
        value *= rate / 1000.0;
    else if (unit.isNotEmpty() && unit != "smp" && !unit.startsWith("smp /"))
    {
        updateWindowControls();
        return;
    }
    setWindowSamples(juce::roundToInt(std::clamp(value,
                     static_cast<double>(minWindowSamples), static_cast<double>(maxWindowSamples))));
}

void SignalInspector::updateWindowControls()
{
    window.setText(juce::String(windowSamples()) + " smp / "
                       + juce::String(windowSamples() * 1000.0 / rate, 2) + " ms",
                   juce::dontSendNotification);
}

void SignalInspector::setWindowSamples(int samples)
{
    if (samples != windowSamples())
    {
        const auto start = viewStart();
        const auto left = std::max(oldest(), selected - windowSamples());
        const auto available = written - left;
        if (written > oldest() && !capture.isTransportRunning())
        {
            if (available >= minWindowSamples)
                samples = static_cast<int>(std::min<std::int64_t>(samples, available));
            displayedWindowSamples = samples;
            following = false;
            selected = std::min(written, left + windowSamples());
            pinnedView = std::clamp(start, selected - visibleSamples(), left);
            cursor.setValue(static_cast<double>(selected), juce::dontSendNotification);
        }
        else
        {
            displayedWindowSamples = samples;
            pinnedView.reset();
        }
        updateWindow();
    }
    updateWindowControls();
}

SignalInspector::~SignalInspector() { capture.enabled.store(false); }

void SignalInspector::visibilityChanged()
{
    capture.enabled.store(isShowing());
}

std::int64_t SignalInspector::oldest() const
{
    return std::max<std::int64_t>(0, written - static_cast<std::int64_t>(history.size()));
}

float SignalInspector::sample(std::int64_t index) const
{
    return index >= oldest() && index < written ? history[index % history.size()] : 0.0f;
}

void SignalInspector::transform(std::int64_t end, int length, juce::dsp::FFT& fft)
{
    std::fill(fftData.begin(), fftData.end(), 0.0f);
    for (int i = 0; i < length; ++i)
        fftData[i] = sample(end - length + i)
                   * (.5f - .5f * std::cos(juce::MathConstants<float>::twoPi * i / (length - 1)));
    fft.performFrequencyOnlyForwardTransform(fftData.data(), true);
}

float SignalInspector::spectrumLevel(float position, int fftSize, int length, bool contrast) const
{
    const auto amplitudeAt = [&](float index)
    {
        index = std::clamp(index, 0.0f, fftSize * 0.5f);
        const int lo = std::min(static_cast<int>(index), fftSize / 2 - 1);
        return juce::jmap(index - lo, fftData[lo], fftData[lo + 1]) * 4 / length;
    };
    const auto amplitude = amplitudeAt(position);
    if (!contrast)
        return juce::Decibels::gainToDecibels(amplitude, -90.0f);

    // Sample past the center of the window's main lobe on both sides.
    const auto offset = std::max(2.0f * fftSize / length, position * 0.08f);
    const auto background = std::max({amplitudeAt(position - offset),
                                      amplitudeAt(position + offset), 0.000316f});
    return std::clamp(juce::Decibels::gainToDecibels(amplitude / background), 0.0f, 30.0f);
}

void SignalInspector::timerCallback()
{
    const auto read = capture.fifo.read(capture.fifo.getNumReady());
    if (!isShowing())
        return;
    const auto starts = capture.playbackStarts.load(std::memory_order_acquire);
    if (observedStarts != starts)
    {
        observedStarts = starts;
        following = true;
        pinnedView.reset();
    }
    const int nextRate = capture.sampleRate.load();
    if (nextRate != rate)
    {
        rate = nextRate;
        history.assign(static_cast<std::size_t>(rate) * 30, 0.0f);
        spectrogram.clear(spectrogram.getBounds());
        contrastSpectrogram.clear(contrastSpectrogram.getBounds());
        written = selected = 0;
        nextColumn = hop;
        zoomSamples = rate * 4;
        updateWindowControls();
    }
    const auto before = written;
    read.forEach([&](int index)
    {
        history[written % history.size()] = capture.samples[index];
        ++written;
    });
    if (written == before)
        return;

    for (; nextColumn <= written; nextColumn += hop)
    {
        transform(nextColumn, 2048, historyFft);
        const int column = static_cast<int>((nextColumn / hop) % columns);
        for (int y = 0; y < bins; ++y)
        {
            const auto position = frequency(y, rate) * 2048 / rate;
            const auto db = spectrumLevel(position, 2048, 2048, false);
            spectrogram.setPixelAt(column, bins - 1 - y, spectralColour(db));
            const auto peakContrast = spectrumLevel(position, 2048, 2048, true);
            contrastSpectrogram.setPixelAt(column, bins - 1 - y, spectralColour(peakContrast * 3 - 90));
        }
    }
    if (following)
        selected = written;
    else if (selected < std::min(written, oldest() + windowSamples()))
    {
        selected = std::min(written, oldest() + windowSamples());
        pinnedView.reset();
    }
    cursor.setRange(static_cast<double>(oldest()), static_cast<double>(written), 1);
    cursor.setValue(static_cast<double>(selected), juce::dontSendNotification);
    updateWindow();
}

void SignalInspector::updateWindow()
{
    const int length = windowSamples();
    transform(selected, length, windowFft);
    for (int y = 0; y < bins; ++y)
    {
        const float index = frequency(y, rate) * 8192 / rate;
        spectrum[y] = spectrumLevel(index, 8192, length, spectralContrast.getToggleState());
    }
    float energy = 0, peak = 0;
    for (auto i = std::max(oldest(), selected - length); i < selected; ++i)
    {
        const auto x = sample(i);
        energy += x * x;
        peak = std::max(peak, std::abs(x));
    }
    levelLabel.setText("RMS " + juce::String(std::sqrt(energy / length), 4)
                        + "   Peak " + juce::String(peak, 4), juce::dontSendNotification);
    timeLabel.setText(juce::String(selected / static_cast<double>(rate), 4) + " s   ·   #"
                       + juce::String(selected), juce::dontSendNotification);
    repaint();
}

std::int64_t SignalInspector::visibleSamples() const
{
    return std::max(windowSamples(), zoomSamples);
}

std::int64_t SignalInspector::viewStart() const
{
    const auto span = visibleSamples();
    if (!following && pinnedView)
        return *pinnedView;
    if (following)
        return written - span;
    return selected - (span + windowSamples()) / 2;
}

juce::Rectangle<int> SignalInspector::plot() const { return {12, 40, getWidth() - 230, getHeight() - 81}; }

void SignalInspector::mouseDown(const juce::MouseEvent& event)
{
    if (!plot().contains(event.getPosition()))
        return;
    const auto area = plot();
    pinnedView = viewStart();
    const auto clicked = *pinnedView + visibleSamples() * (event.x - area.getX()) / area.getWidth();
    dragOffset = clicked >= selected - windowSamples() && clicked <= selected ? selected - clicked : 0;
    following = false;
    mouseDrag(event);
}

void SignalInspector::mouseDrag(const juce::MouseEvent& event)
{
    if (!pinnedView)
        return;
    const auto area = plot();
    const auto x = std::clamp(event.x, area.getX(), area.getRight());
    seekWindowEnd(viewStart() + visibleSamples() * (x - area.getX()) / area.getWidth() + dragOffset, true);
}

void SignalInspector::seekWindowEnd(std::int64_t end, bool keepViewport)
{
    const auto earliestEnd = std::min(written, oldest() + windowSamples());
    const auto target = std::clamp(end, earliestEnd, written);
    // Scale the magnet to the visible span, with a 50 ms cap at overview zoom.
    const auto snapDistance = std::clamp<std::int64_t>(visibleSamples() / 20, 1, std::max(1, rate / 20));
    const bool approachingEnd = end > selected || end >= written;
    following = approachingEnd && written > oldest() && capture.isTransportRunning()
             && written - target <= snapDistance;
    if (following || !keepViewport)
        pinnedView.reset();
    selected = following ? written : target;
    cursor.setValue(static_cast<double>(selected), juce::dontSendNotification);
    updateWindow();
}

void SignalInspector::mouseWheelMove(const juce::MouseEvent& event,
                                     const juce::MouseWheelDetails& wheel)
{
    const auto area = plot();
    if (!area.contains(event.getPosition()))
    {
        juce::Component::mouseWheelMove(event, wheel);
        return;
    }
    if (event.mods.isShiftDown() && !event.mods.isCommandDown())
    {
        // A mostly vertical trackpad gesture can still contain horizontal drift.
        const double delta = std::abs(wheel.deltaX) >= std::abs(wheel.deltaY)
                           ? wheel.deltaX : wheel.deltaY;
        if (delta == 0.0)
            return;
        const auto span = visibleSamples();
        const auto magnitude = std::max(1LL, std::llround(span * std::abs(delta)));
        const auto step = delta > 0.0 ? magnitude : -magnitude;
        seekWindowEnd(selected - static_cast<std::int64_t>(step));
        return;
    }
    if (!event.mods.isCommandDown() || wheel.deltaY == 0.0f)
    {
        juce::Component::mouseWheelMove(event, wheel);
        return;
    }

    zoomBy(std::exp(-2.0 * wheel.deltaY),
           (event.x - area.getX()) / static_cast<double>(area.getWidth()));
}

void SignalInspector::zoomBy(double factor, double position)
{
    const auto previousSpan = visibleSamples();
    const double anchor = viewStart() + position * previousSpan;
    zoomSamples = juce::roundToInt(std::clamp(previousSpan * factor,
        static_cast<double>(windowSamples()), rate * 8.0));
    if (!following)
    {
        const auto start = static_cast<std::int64_t>(std::llround(anchor - position * visibleSamples()));
        const auto span = visibleSamples();
        if (span >= windowSamples())
            pinnedView = std::clamp(start, selected - span, selected - windowSamples());
    }
    repaint();
}

void SignalInspector::resized()
{
    windowLabel.setBounds(12, 4, 55, 24);
    window.setBounds(69, 4, 163, 24);
    timeLabel.setBounds(241, 4, 156, 24);
    levelLabel.setBounds(403, 4, 162, 24);
    spectralContrast.setBounds(568, 4, 86, 24);
    const auto area = plot();
    zoomIn.setBounds(area.getRight() - 29, area.getY() + 6, 23, 22);
    zoomOut.setBounds(area.getRight() - 29, area.getY() + 33, 23, 22);
    cursor.setBounds(12, getHeight() - 31, getWidth() - 24, 25);
}

void SignalInspector::paintDetailedSpectrum(juce::Graphics& g, juce::Rectangle<int> area,
                                            std::int64_t start, std::int64_t span)
{
    const int length = windowSamples();
    const int fftSize = juce::nextPowerOfTwo(std::min(8192, length * 2));
    const int count = std::max(1, static_cast<int>(std::min<std::int64_t>(
        span, std::min(area.getWidth(), fftSize >= 4096 ? 192 : 384))));
    // A frozen viewport reuses its columns until its bounds or analysis window change.
    if (!detailImage.isValid() || detailImage.getWidth() != count
        || start != detailStart || span != detailSpan || length != detailWindow
        || rate != detailRate || std::min(written, start + span) != detailWritten)
    {
        if (detailFft == nullptr || detailFft->getSize() != fftSize)
            detailFft = std::make_unique<juce::dsp::FFT>(juce::roundToInt(std::log2(fftSize)));
        detailImage = juce::Image(juce::Image::RGB, count, bins, false);
        juce::Image::BitmapData pixels(detailImage, juce::Image::BitmapData::writeOnly);
        const bool contrast = spectralContrast.getToggleState();
        for (int x = 0; x < count; ++x)
        {
            const auto end = start + span * (2 * x + 1) / (2 * count) + 1;
            const bool available = end > oldest() && end <= written;
            if (available)
                transform(end, length, *detailFft);
            for (int y = 0; y < bins; ++y)
            {
                auto colour = panel;
                if (available)
                {
                    const float position = frequency(y, rate) * fftSize / rate;
                    const auto db = spectrumLevel(position, fftSize, length, contrast);
                    colour = spectralColour(contrast ? db * 3 - 90 : db);
                }
                pixels.setPixelColour(x, bins - 1 - y, colour);
            }
        }
        detailStart = start;
        detailSpan = span;
        detailWindow = length;
        detailRate = rate;
        detailWritten = std::min(written, start + span);
    }
    g.drawImage(detailImage, area.toFloat());
}

void SignalInspector::paint(juce::Graphics& g)
{
    const auto area = plot();
    const auto spectral = area.withTrimmedBottom(waveHeight);
    const auto waveform = area.withTrimmedTop(spectral.getHeight());
    const auto instant = spectral.withX(area.getRight() + 55).withWidth(150);
    const bool contrast = spectralContrast.getToggleState();
    g.setColour(panel);
    g.fillRect(area);
    g.fillRect(instant);
    const auto start = viewStart();
    const auto span = visibleSamples();
    const auto xFor = [&](std::int64_t index)
    {
        return area.getX() + static_cast<float>(index - start) * area.getWidth() / span;
    };
    {
        juce::Graphics::ScopedSaveState clip(g);
        g.reduceClipRegion(spectral);
        g.setImageResamplingQuality(juce::Graphics::lowResamplingQuality);
        if (span < static_cast<std::int64_t>(area.getWidth()) * hop / 4)
            paintDetailedSpectrum(g, spectral, start, span);
        else for (auto end = std::max(hop * (start / hop), hop * (oldest() / hop + 1));
                  end < nextColumn && end <= start + span + hop; end += hop)
        {
            const int x = static_cast<int>(std::floor(xFor(end - hop)));
            const int right = static_cast<int>(std::ceil(xFor(end)));
            g.drawImage(contrast ? contrastSpectrogram : spectrogram, x, spectral.getY(), right - x, spectral.getHeight(),
                        static_cast<int>((end / hop) % columns), 0, 1, bins);
        }
    }
    const auto yFor = [&](float value) { return waveform.getCentreY() - value * waveform.getHeight() * .47f; };
    g.setColour(muted.withAlpha(.38f));
    g.drawHorizontalLine(waveform.getCentreY(), area.getX(), area.getRight());
    {
        juce::Graphics::ScopedSaveState clip(g);
        g.reduceClipRegion(waveform);
        g.setColour(accent);
        if (span <= area.getWidth())
        {
            for (auto i = std::max(oldest(), start); i < std::min(written, start + span); ++i)
            {
                const auto y = yFor(sample(i));
                g.drawLine(xFor(i), y, xFor(i + 1), y);
                g.fillEllipse(xFor(i) - 1.4f, y - 1.4f, 2.8f, 2.8f);
            }
        }
        else
        {
            for (int pixel = 0; pixel < area.getWidth(); ++pixel)
            {
                const auto first = std::max(oldest(), start + span * pixel / area.getWidth());
                const auto end = std::min(written, start + span * (pixel + 1) / area.getWidth());
                if (end <= first)
                    continue;
                float lo = sample(first), hi = lo;
                for (auto i = first + 1; i < end; ++i)
                {
                    lo = std::min(lo, sample(i));
                    hi = std::max(hi, sample(i));
                }
                g.drawVerticalLine(area.getX() + pixel, yFor(hi), std::max(yFor(hi) + 1, yFor(lo)));
            }
        }
    }
    const auto windowStart = std::max(oldest(), selected - windowSamples());
    if (selected >= start && windowStart <= start + span)
    {
        const float left = std::clamp(xFor(windowStart), static_cast<float>(area.getX()),
                                      static_cast<float>(area.getRight()));
        const float right = std::clamp(xFor(selected), static_cast<float>(area.getX()),
                                       static_cast<float>(area.getRight()));
        const float boxLeft = std::max(static_cast<float>(area.getX()), std::min(left, right - 4.0f));
        const juce::Rectangle<float> selection(boxLeft, static_cast<float>(area.getY() + 1),
                                               std::max(4.0f, right - left),
                                               static_cast<float>(area.getHeight() - 2));
        g.setColour(accent.withAlpha(.15f));
        g.fillRect(selection);
        g.setColour(accent);
        g.drawRect(selection, 1.4f);
    }
    juce::Path response;
    for (int i = 0; i < bins; ++i)
    {
        const auto level = contrast ? spectrum[i] / 30.0f : (spectrum[i] + 90.0f) / 90.0f;
        const float x = instant.getX() + instant.getWidth() * std::clamp(level, 0.0f, 1.0f);
        const float y = instant.getBottom() - (instant.getHeight() - 1.0f) * i / (bins - 1);
        if (i == 0) response.startNewSubPath(x, y); else response.lineTo(x, y);
    }
    g.strokePath(response, juce::PathStrokeType(1.4f));
    g.setColour(ink);
    g.setFont(12.0f);
    g.drawText(contrast ? "dB above local floor" : "dBFS",
               instant.withY(instant.getY() + 4).withHeight(16).reduced(5, 0), juce::Justification::centredRight);
    const auto dbAxis = instant.withY(instant.getBottom() + 3).withHeight(18);
    g.drawText(contrast ? "0" : "-90", dbAxis, juce::Justification::centredLeft);
    g.drawText(contrast ? "+30 dB" : "0 dBFS", dbAxis, juce::Justification::centredRight);
    for (const int hz : {50, 100, 250, 500, 1000, 2500, 5000, 10000})
    {
        const float unit = std::log(hz / 40.0f) / std::log(std::min(20000.0, rate * .5) / 40.0);
        if (unit <= 1)
            g.drawText(juce::String(hz), area.getRight() + 5,
                       juce::roundToInt(spectral.getBottom() - unit * spectral.getHeight()) - 6,
                       45, 12, juce::Justification::centredLeft);
    }
    g.drawText(juce::String(span * 1000.0 / rate, 2) + " ms visible",
               area.getX(), area.getBottom() + 1, 140, 16, juce::Justification::centredLeft);
}
