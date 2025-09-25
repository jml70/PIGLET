%prism_update;
for epoch = 0:5
    prism_kriging;
    %prism_update;
    drawnow;
end